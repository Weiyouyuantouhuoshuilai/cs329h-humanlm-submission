"""Read the last native PPO minibatch's FSDP1 gradient without mutating it."""
from dataclasses import dataclass
import hashlib
import math

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy

from humanlm_project.rq4.tac.config import PROJECTION_DIM, PROJECTION_LAYERS, PROJECTION_SEED


@dataclass(frozen=True)
class Shard:
    flat_parameter: torch.nn.Parameter
    name: str
    numel: int
    local_offset: int
    parameter_offset: int
    length: int


def named_shards(model, layer_count, last_layers):
    selected = {f"model.layers.{i}" for i in range(layer_count - last_layers, layer_count)}
    shards, sizes, seen = [], {}, set()
    for module_name, module in model.named_modules():
        if not isinstance(module, FSDP) or module._handle is None:
            continue
        flat = module._handle.flat_param
        prefix = ".".join(part for part in module_name.split(".")
                          if part and part != "_fsdp_wrapped_module")
        for relative, numel, info in zip(flat._fqns, flat._numels, flat._shard_param_infos, strict=True):
            full_name = ".".join(part for part in (prefix, relative) if part)
            layer = ".".join(full_name.split(".")[:3])
            if layer not in selected or not flat.requires_grad:
                continue
            if (module.sharding_strategy not in (ShardingStrategy.FULL_SHARD, ShardingStrategy.NO_SHARD)
                    or module._use_orig_params
                    or dist.get_world_size(module.process_group) != dist.get_world_size()
                    or (dist.get_world_size() > 1 and module.sharding_strategy != ShardingStrategy.FULL_SHARD)):
                raise RuntimeError("TAC requires native FSDP1 flat parameters sharded across the actor world")
            if full_name in sizes:
                raise RuntimeError(f"Duplicate FSDP logical parameter: {full_name}")
            sizes[full_name] = numel
            seen.add(layer)
            if info.in_shard:
                start = info.intra_param_start_idx
                length = info.numel_in_shard
                if start < 0 or start + length > numel:
                    raise RuntimeError(f"Invalid FSDP shard slice: {full_name}")
                shards.append(Shard(flat, full_name, numel, info.offset_in_shard, start, length))
    if seen != selected:
        raise RuntimeError(f"FSDP did not expose the requested Qwen decoder layers: {sorted(selected - seen)}")
    return shards, sum(sizes.values())


class Rademacher:
    """Generate one canonical block per logical parameter range at a time."""

    def __init__(self, device, dimension, seed, block_rows=4096):
        self.signs = torch.empty((block_rows, dimension), dtype=torch.float32, device=device)
        self.generator = torch.Generator(device=device)
        self.seed = seed
        self.dimension = dimension
        self.block_rows = block_rows

    def accumulate(self, result, values, *, name, offset, parameter_size):
        for block in range(offset // self.block_rows, (offset + values.numel() - 1) // self.block_rows + 1):
            begin = block * self.block_rows
            end = min(begin + self.block_rows, parameter_size)
            left, right = max(begin, offset), min(end, offset + values.numel())
            key = f"{self.seed}:{name}:{block}".encode()
            self.generator.manual_seed(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little"))
            signs = self.signs[:end - begin].bernoulli_(0.5, generator=self.generator)
            signs.mul_(2).sub_(1)
            result.addmv_(signs[left - begin:right - begin].T, values[left - offset:right - offset])


class FSDPGradientProjector:
    """Apply the TAC diagnostic projection to the selected actor-gradient shards."""
    def __init__(self, model, *, layer_count, last_layers=PROJECTION_LAYERS, dimension=PROJECTION_DIM,
                 seed=PROJECTION_SEED, block_rows=4096):
        if not isinstance(model, FSDP) or not 0 < last_layers <= layer_count:
            raise RuntimeError("TAC projection requires an FSDP1 model with the selected decoder blocks")
        self.shards, self.expected = named_shards(model, layer_count, last_layers)
        self.device = next(model.parameters()).device
        self.dimension, self.seed, self.block_rows = dimension, seed, block_rows

    @torch.no_grad()
    def capture(self):
        sketch = torch.zeros(self.dimension, dtype=torch.float32, device=self.device)
        # FP64 also represents coverage counts exactly for the whole selected subspace.
        norm_squared = torch.zeros((), dtype=torch.float64, device=self.device)
        count = 0
        projector = Rademacher(self.device, self.dimension, self.seed, self.block_rows)
        for part in self.shards:
            gradient = part.flat_parameter.grad
            if gradient is None:
                continue
            values = gradient.detach().flatten().narrow(0, part.local_offset, part.length).float()
            projector.accumulate(sketch, values, name=part.name, offset=part.parameter_offset,
                                 parameter_size=part.numel)
            norm_squared.add_(torch.dot(values, values))
            count += part.length
        reduced = torch.cat((sketch.double(), norm_squared.reshape(1), norm_squared.new_tensor([count])))
        dist.all_reduce(reduced)
        if int(reduced[-1].item()) != self.expected:
            raise RuntimeError("TAC gradient coverage mismatch across FSDP ranks")
        sketch = reduced[:-2].float().div_(math.sqrt(self.dimension))
        if not torch.isfinite(sketch).all() or not torch.isfinite(reduced[-2]):
            raise RuntimeError("TAC observed a nonfinite FSDP gradient")
        return sketch, float(reduced[-2].sqrt())


def actor_projection(actor, metrics):
    """Construct the actor-side gradient probe for the configured TAC projection scope."""
    from time import perf_counter

    if actor.scaler is not None:
        raise RuntimeError("TAC expects the native BF16 actor without gradient scaling")
    start = perf_counter()
    if not hasattr(actor, "_tac_projector"):
        model = actor.actor_module
        actor._tac_projector = FSDPGradientProjector(
            model, layer_count=model.module.config.num_hidden_layers)
    sketch, norm = actor._tac_projector.capture()
    metrics["tac_projected_gradient"] = sketch.cpu().tolist() if dist.get_rank() == 0 else None
    metrics["tac/projection_seconds"] = perf_counter() - start
    metrics["tac/selected_grad_norm"] = norm
