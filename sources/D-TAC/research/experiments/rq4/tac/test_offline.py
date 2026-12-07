"""Offline acceptance. Run against the isolated, compiled VERL source."""
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import StateDictType
from torchdata.stateful_dataloader import StatefulDataLoader
from verl import DataProto
from verl.utils.import_utils import load_extern_object

from humanlm_project.io import digest, write_json
from humanlm_project.rq4.tac import driver
from humanlm_project.rq4.tac.config import ARMS, BATCH, GROUP, HORIZON, PROJECTION_DIM
from humanlm_project.rq4.tac.projection import FSDPGradientProjector, Rademacher
from humanlm_project.rq4.tac.sampling import Schedule


class ToyRows:
    def __init__(self):
        self.ids = tuple(f"row-{i}" for i in range(HORIZON * BATCH))
        self._original_len = len(self.ids)
        self.state_names = ARMS
        self.is_train = True
        self.dataframe = {"extra_info": [{"research_sample_id": name} for name in self.ids]}

    def __len__(self):
        return len(ARMS) * len(self.ids)

    def __getitem__(self, i):
        return i

    def info(self, i):
        return {"state_name": ARMS[i // len(self.ids)], "research_sample_id": self.ids[i % len(self.ids)]}


class ToyPolicy(nn.Module):
    def __init__(self, rank=None):
        super().__init__()
        self.model = nn.Module()
        layers = [nn.Linear(5, 5) for _ in range(6)]
        if rank is not None:
            layers = [FSDP(layer, device_id=torch.device("cpu")) for layer in layers]
        self.model.layers = nn.ModuleList(layers)
        self.lm_head = nn.Linear(5, 3)

    def forward(self, batch):
        for layer in self.model.layers:
            batch = torch.tanh(layer(batch)) + batch
        return self.lm_head(batch)


def sharded_worker(rank, world_size, directory):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{directory}/rendezvous", rank=rank,
                            world_size=world_size)
    try:
        matrix = torch.arange(world_size * 30, dtype=torch.float32).reshape(world_size, 6, 5) / 50
        torch.manual_seed(123)
        plain = ToyPolicy()
        plain(matrix.flatten(0, 1)).square().mean().backward()
        expected = torch.zeros(67)
        rademacher = Rademacher(torch.device("cpu"), 67, 3407, block_rows=7)
        expected_norm = 0.0
        for name, parameter in plain.named_parameters():
            if not any(name.startswith(f"model.layers.{i}.") for i in range(2, 6)):
                continue
            grad = parameter.grad.flatten()
            rademacher.accumulate(expected, grad, name=name, offset=0, parameter_size=grad.numel())
            expected_norm += float(grad.square().sum())
        expected /= math.sqrt(expected.numel())

        results = []
        raw_error = 0.0
        for observe in (True, False):
            torch.manual_seed(123)
            policy = FSDP(ToyPolicy(rank), device_id=torch.device("cpu"))
            optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
            policy(matrix[rank]).square().mean().backward()
            if observe:
                projector = FSDPGradientProjector(policy, layer_count=6, last_layers=4,
                                                  dimension=67, block_rows=7)
                assert projector.expected == 120
                before = [p.grad.clone() for p in policy.parameters()]
                sketch, norm = projector.capture()
                torch.testing.assert_close(sketch, expected, atol=2e-7, rtol=3e-5)
                assert math.isclose(norm, math.sqrt(expected_norm), abs_tol=2e-7)
                assert all(torch.equal(g, p.grad) for g, p in zip(before, policy.parameters(), strict=True))
                raw_error = float((sketch - expected).abs().max())
            optimizer.step()
            scheduler.step()
            results.append([p.detach().clone() for p in policy.parameters()])
        assert all(torch.equal(a, b) for a, b in zip(*results, strict=True))
        path = Path(directory) / f"actor-rank-{rank}.pt"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            with FSDP.state_dict_type(policy, StateDictType.SHARDED_STATE_DICT):
                torch.save({"model": policy.state_dict(), "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(), "rng": torch.get_rng_state()}, path)
            torch.manual_seed(777)
            restored = FSDP(ToyPolicy(rank), device_id=torch.device("cpu"))
            restored_opt = torch.optim.AdamW(restored.parameters(), lr=1e-3)
            restored_sched = torch.optim.lr_scheduler.LambdaLR(restored_opt, lambda step: 1.0)
            saved = torch.load(path, weights_only=False)
            with FSDP.state_dict_type(restored, StateDictType.SHARDED_STATE_DICT):
                restored.load_state_dict(saved["model"])
        restored_opt.load_state_dict(saved["optimizer"])
        restored_sched.load_state_dict(saved["scheduler"])

        resumed_results = []
        for model, opt, lr in ((policy, optimizer, scheduler), (restored, restored_opt, restored_sched)):
            torch.set_rng_state(saved["rng"])
            opt.zero_grad()
            model(matrix[rank] + torch.rand(())).square().mean().backward()
            opt.step()
            lr.step()
            resumed_results.append([p.detach().clone() for p in model.parameters()])
        assert all(torch.equal(a, b) for a, b in zip(*resumed_results, strict=True))
        if rank == 0:
            print(f"FSDP vs full gradient max |difference|: {raw_error:.3g}; "
                  "AdamW params bitwise equal with projection and after shard restore")
    finally:
        dist.destroy_process_group()


class OfflineAcceptance(unittest.TestCase):
    def make_loader(self, directory):
        rows = ToyRows()
        manifest = {"ids": rows.ids}
        document = Path(directory) / "manifest.json"
        write_json(document, manifest)
        config = SimpleNamespace(research=SimpleNamespace(tac_manifest=document))
        klass = load_extern_object(str(Path(driver.__file__).resolve()), "TACSampler")
        with patch.dict(klass.__init__.__globals__, {"baseline": lambda: {
            "science": {"training_manifest_sha256": digest(manifest)}
        }}):
            sampler = klass(rows, config)
        return rows, sampler, StatefulDataLoader(rows, sampler=sampler, batch_size=BATCH,
                                                 num_workers=0, drop_last=True)

    def advance(self, step, loader, sampler, rows, output_dir, *, check_membership=True):
        indices = next(loader).tolist()
        infos = [rows.info(index) for index in indices]
        raw = DataProto.from_dict(tensors={"indices": torch.tensor(indices)},
                                 non_tensors={"extra_info": np.array(infos, dtype=object)})
        sampler.verify_batch(raw, step)
        local_rng = torch.Generator().manual_seed(step)
        advantages = torch.randn((BATCH * GROUP, 5), generator=local_rng) * (step / 30)
        mask = torch.arange(5).expand_as(advantages) < torch.arange(1, BATCH * GROUP + 1)[:, None] % 6
        advantages[~mask] = float("nan")
        ordered = torch.randperm(BATCH * GROUP, generator=local_rng)
        groups = [index // GROUP for index in ordered.tolist()]
        batch = DataProto.from_dict(tensors={"advantages": advantages[ordered], "response_mask": mask[ordered]},
                                    non_tensors={"uid": np.array(groups, dtype=object),
                                                 "extra_info": np.array([infos[i] for i in groups], dtype=object)})
        sampler.verify_batch(batch, step, rollouts=True)
        if check_membership and step == 1:
            modified = DataProto.from_dict(tensors={"indices": torch.tensor(indices)},
                                          non_tensors={"extra_info": np.array(infos, dtype=object)})
            modified.non_tensor_batch["extra_info"][0] = {**infos[0], "state_name": "response"}
            with self.assertRaisesRegex(RuntimeError, "single-task"):
                sampler.verify_batch(modified, step)
            with self.assertRaisesRegex(RuntimeError, "fully committed"):
                sampler.state_dict()
        sketch = torch.randn(PROJECTION_DIM, generator=local_rng).tolist()
        worker_results = DataProto.concat([
            DataProto(meta_info={"metrics": {"tac_projected_gradient": None, "actor/grad_norm": 1.0}}),
            DataProto(meta_info={"metrics": {"tac_projected_gradient": sketch, "actor/grad_norm": 1.0}}),
        ])
        metrics = worker_results.meta_info["metrics"]
        selected = driver.take_projection(metrics)
        self.assertNotIn("tac_projected_gradient", metrics)
        sampler.commit_batch(batch, step, selected, metrics, output_dir)
        return indices, metrics

    def test_resume_through_warmup_and_adaptation(self):
        with tempfile.TemporaryDirectory() as folder:
            rows, sampler, loader = self.make_loader(folder)
            iterator = iter(loader)
            checkpoints, trace = {}, []
            for step in range(1, 51):
                trace.append(self.advance(step, iterator, sampler, rows, folder))
                if step in (25, 38):
                    path = Path(folder) / f"global_step_{step}" / "data.pt"
                    path.parent.mkdir()
                    torch.save(loader.state_dict(), path)
                    checkpoints[step] = path
            final = sampler.state_dict()
            for start in (25, 38):
                rows2, resumed, loader2 = self.make_loader(folder)
                loader2.load_state_dict(torch.load(checkpoints[start], weights_only=False))
                iterator2 = iter(loader2)
                for step in range(start + 1, 51):
                    self.assertEqual(self.advance(step, iterator2, resumed, rows2, folder), trace[step - 1])
                self.assertEqual(resumed.state_dict(), final)

            tasks = [ARMS[batch[0] // len(rows.ids)] for batch, _ in trace]
            for start in range(0, 30, 6):
                self.assertEqual(set(tasks[start:start + 6]), set(ARMS))
            for arm in range(len(ARMS)):
                indices = [index for batch, _ in trace for index in batch if index // len(rows.ids) == arm]
                self.assertEqual(len(indices), len(set(indices)))
            self.assertEqual(set(final["last_valid"]), set(ARMS))
            self.assertTrue(any(abs(q) > 1e-4 for q in final["controller"]["q_values"]))
            self.assertEqual(len(final["controller"]["transfer_metric"]["last_pairwise_transfer"]), 30)

    def test_zero_and_nonfinite_projection(self):
        schedule = Schedule(HORIZON * BATCH, "fixture")
        advantages, mask = torch.ones((2, 4)), torch.ones((2, 4), dtype=torch.bool)
        schedule.begin()
        with self.assertRaisesRegex(RuntimeError, "nonfinite"):
            schedule.commit(1, advantages, mask, [float("nan")] * PROJECTION_DIM)
        self.assertEqual(schedule.completed, 0)
        report = schedule.commit(1, advantages, mask, [0.0] * PROJECTION_DIM)
        self.assertFalse(report["projection_valid"])
        self.assertFalse(schedule.controller.transfer_metric.domain_projected_ema)
        corrupt = schedule.state_dict()
        corrupt["completed"] = 0
        with self.assertRaisesRegex(ValueError, "inconsistent progress"):
            schedule.load_state_dict(corrupt)

    def test_real_two_rank_fsdp_and_unsharded_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            mp.spawn(sharded_worker, args=(2, folder), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
