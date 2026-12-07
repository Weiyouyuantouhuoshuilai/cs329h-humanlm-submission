"""J-PAC-7 integration using native rollout tensors and the existing PAC telemetry."""
from collections import Counter, defaultdict
from pathlib import Path

from verl.experimental.dataset.sampler import AbstractSampler

from humanlm_project.io import digest, read_json, write_json
from humanlm_project.rq4.observability import record_batch
from humanlm_project.rq4.pac import step_statistics
from humanlm_project.rq4.j_pac7.sampling import ARMS, BATCH, GROUP, STOP, SamplingState


class JointPACSampler(AbstractSampler):
    def __init__(self, data_source, data_config):
        bundle = read_json(data_config.research.pac_bundle)
        self.ids = tuple(row["research_sample_id"] for row in data_source.dataframe["extra_info"])
        if (tuple(data_source.state_names) != ARMS or data_source._original_len != len(self.ids)
                or len(data_source) != len(self.ids) * len(ARMS)
                or digest(list(self.ids)) != bundle["ids_sha256"]
                or digest(bundle["indices"]) != bundle["permutation_sha256"]):
            raise ValueError("J-PAC-7 dataset order differs from the audited J-orig manifest")
        self.state = SamplingState(bundle["indices"], len(self.ids), digest(bundle), seed=bundle["seed"])
        self.current = iter(())
        self.tokenizer = getattr(data_source, "tokenizer", None)
        self.response_limit = data_config.get("max_response_length")

    def __len__(self):
        return BATCH * STOP

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self.current)
        except StopIteration:
            self.current = iter(self.state.next_batch())
            return next(self.current)

    def state_dict(self):
        return self.state.state_dict()

    def load_state_dict(self, state):
        self.state.load_state_dict(state)
        self.current = iter(())

    def verify_step(self, step):
        if self.state.pending is None or self.state.controller.completed + 1 != step:
            raise RuntimeError("Actor and sampler checkpoint steps differ")

    def commit_batch(self, batch, step, metrics, run_dir):
        self.verify_step(step)
        mask = batch.batch["response_mask"].bool()
        lengths = mask.sum(-1)
        reward = batch.batch["token_level_rewards"].masked_fill(~mask, 0).sum(-1)
        advantage = batch.batch["advantages"].masked_fill(~mask, 0).abs().sum(-1) / lengths.clamp_min(1)
        groups, keys = defaultdict(list), {}
        for uid, info, r, a, length in zip(batch.non_tensor_batch["uid"], batch.non_tensor_batch["extra_info"],
                                            reward.tolist(), advantage.tolist(), lengths.tolist(), strict=True):
            key = (info["state_name"], info["research_sample_id"])
            if keys.setdefault(uid, key) != key:
                raise ValueError("One native GRPO UID covered multiple task/sample pairs")
            groups[uid].append((r, a, length > 0))
        pending = self.state.pending.copy()
        expected = Counter((self.state.arm(i), self.ids[i % len(self.ids)]) for i in pending)
        if Counter(keys.values()) != expected or any(len(g) != GROUP for g in groups.values()):
            raise ValueError("Actual GRPO groups differ from the selected batch")
        by_arm = defaultdict(list)
        for uid, (arm, _) in keys.items():
            by_arm[arm].append(groups[uid])
        report = self.state.commit(step, step_statistics(by_arm, arms=ARMS))
        for arm, row in report.items():
            for key, value in row.items():
                if isinstance(value, (float, int)):
                    metrics[f"pac/{arm}/{key}"] = value
                elif key in ("prior", "posterior"):
                    metrics[f"pac/{arm}/{key}_mean"], metrics[f"pac/{arm}/{key}_variance"] = value
        record_batch(run_dir, step, batch, pending, self.state, self.ids, report,
                     self.tokenizer, self.response_limit, metrics)
        write_json(Path(run_dir) / "pac_steps" / f"{step:04d}.json", {"step": step, "tasks": report})
