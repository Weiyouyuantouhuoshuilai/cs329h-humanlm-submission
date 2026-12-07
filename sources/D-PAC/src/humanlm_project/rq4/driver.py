"""VERL driver-side sampler and post-actor observation hook."""
from collections import Counter, defaultdict
from pathlib import Path

from verl.experimental.dataset.sampler import AbstractSampler

from humanlm_project.io import digest, read_json, write_json
from humanlm_project.rq4.pac import ARMS, BATCH, GROUP, SamplingState, step_statistics


class PACSampler(AbstractSampler):
    def __init__(self, data_source, data_config):
        bundle = read_json(data_config.research.pac_bundle)
        self.ids = tuple(row["research_sample_id"] for row in data_source.dataframe["extra_info"])
        if (digest(list(self.ids)) != bundle["ids_sha256"]
                or tuple(data_source.state_names) != ARMS
                or data_source._original_len != len(self.ids)
                or len(data_source) != len(self.ids) * len(ARMS)):
            raise ValueError("D-PAC dataset no longer matches the D-S manifest")
        if digest(bundle["indices"]) != bundle["permutation_sha256"]:
            raise ValueError("D-PAC permutation changed")
        self.state = SamplingState(bundle["indices"], len(self.ids), digest(bundle), seed=bundle["seed"])
        self.current = iter(())
        self._audit_tokenizer = getattr(data_source, "tokenizer", None)
        self._audit_response_limit = data_config.get("max_response_length")

    def __iter__(self):
        return self

    def __len__(self):
        # This is the executable prefix. Hydra's formal optimizer horizon remains 276.
        from humanlm_project.rq4.pac import STOP
        return BATCH * STOP

    def __next__(self):
        try:
            return next(self.current)
        except StopIteration:
            self.current = iter(self.state.next_batch())
            return next(self.current)

    def state_dict(self):
        return self.state.state_dict()

    def load_state_dict(self, state_dict):
        self.state.load_state_dict(state_dict)
        self.current = iter(())

    def verify_step(self, step):
        if self.state.pending is None or self.state.controller.completed + 1 != step:
            raise RuntimeError("PAC loader and model steps differ; restore the full checkpoint")

    def commit_batch(self, batch, step, metrics, run_dir):
        self.verify_step(step)
        mask = batch.batch["response_mask"].bool()
        rewards = batch.batch["token_level_rewards"].masked_fill(~mask, 0).sum(-1)
        advantages = batch.batch["advantages"].masked_fill(~mask, 0).abs().sum(-1)
        response_lengths = mask.sum(-1)
        score_rows = rewards.tolist(), (advantages / response_lengths.clamp_min(1)).tolist()
        by_uid = defaultdict(list)
        owners = {}
        for uid, info, reward, advantage, length in zip(
            batch.non_tensor_batch["uid"], batch.non_tensor_batch["extra_info"],
            *score_rows, response_lengths.tolist(), strict=True,
        ):
            key = (info["state_name"], info["research_sample_id"])
            if owners.setdefault(uid, key) != key:
                raise ValueError("Native GRPO UID spans more than one sample/task")
            by_uid[uid].append((reward, advantage, length > 0))
        expected = Counter((self.state.arm(i), self.ids[i % len(self.ids)]) for i in self.state.pending)
        if Counter(owners.values()) != expected or any(len(g) != GROUP for g in by_uid.values()):
            raise ValueError("Native GRPO prompt groups differ from the PAC sampler")
        groups = defaultdict(list)
        for uid, (arm, _) in owners.items():
            groups[arm].append(by_uid[uid])
        pending = list(self.state.pending)
        report = self.state.commit(step, step_statistics(groups))
        for arm, values in report.items():
            for key in ("planned", "observed", "cumulative", "uniform", "adaptive", "cumulative_uniform", "cumulative_adaptive", "reward", "abs_adv", "learnability", "slope", "progress", "utility", "evidence", "zero_variance_rate"):
                if values[key] is not None:
                    metrics[f"pac/{arm}/{key}"] = values[key]
            for which in ("prior", "posterior"):
                metrics[f"pac/{arm}/{which}_mean"] = values[which][0]
                metrics[f"pac/{arm}/{which}_variance"] = values[which][1]
        from humanlm_project.rq4.observability import record_batch
        record_batch(run_dir, step, batch, pending, self.state, self.ids, report,
                     self._audit_tokenizer, self._audit_response_limit, metrics)
        target = Path(run_dir) / "pac_steps" / f"{step:04d}.json"
        write_json(target, {"step": step, "tasks": report})
