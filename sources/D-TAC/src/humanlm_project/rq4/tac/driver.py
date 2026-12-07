"""Native VERL sampler and driver-side curriculum commit hook."""
from collections import Counter
from pathlib import Path

from verl.experimental.dataset.sampler import AbstractSampler

from humanlm_project.io import digest, read_json, write_json
from humanlm_project.rq4.tac.config import ARMS, BATCH, GROUP, HORIZON, baseline
from humanlm_project.rq4.tac.sampling import Schedule


class TACSampler(AbstractSampler):
    def __init__(self, data_source, data_config):
        manifest = read_json(data_config.research.tac_manifest)
        expected = baseline()["science"]["training_manifest_sha256"]
        self.ids = tuple(row["research_sample_id"] for row in data_source.dataframe["extra_info"])
        if (digest(manifest) != expected or tuple(manifest["ids"]) != self.ids
                or tuple(data_source.state_names) != ARMS or not data_source.is_train
                or data_source._original_len != len(self.ids)
                or len(data_source) != len(self.ids) * len(ARMS)):
            raise ValueError("TAC dataset does not match the frozen state-task training manifest")
        self.schedule = Schedule(len(self.ids), expected)
        self.current = iter(())

    def __iter__(self):
        return self

    def __len__(self):
        return BATCH * HORIZON

    def __next__(self):
        try:
            return next(self.current)
        except StopIteration:
            if self.schedule.completed == HORIZON:
                raise
            self.current = iter(self.schedule.begin())
            return next(self.current)

    def state_dict(self):
        return self.schedule.state_dict()

    def load_state_dict(self, state_dict):
        self.schedule.load_state_dict(state_dict)
        self.current = iter(())

    def _expected(self, step):
        if self.schedule.pending is None or self.schedule.completed + 1 != step:
            raise RuntimeError("TAC loader and model steps differ. Restore the full checkpoint.")
        arm, indices = self.schedule.pending
        return Counter((ARMS[arm], self.ids[i % len(self.ids)]) for i in indices)

    def verify_batch(self, batch, step, *, rollouts=False):
        expected = self._expected(step)
        observed = Counter()
        if rollouts:
            owners, groups = {}, Counter()
            for uid, info in zip(batch.non_tensor_batch["uid"], batch.non_tensor_batch["extra_info"], strict=True):
                key = (info["state_name"], info["research_sample_id"])
                if owners.setdefault(uid, key) != key:
                    raise RuntimeError("TAC GRPO group spans multiple samples or tasks")
                groups[uid] += 1
            if set(groups.values()) != {GROUP}:
                raise RuntimeError("TAC did not receive exactly four rollouts per prompt")
            observed.update(owners.values())
        else:
            observed.update((info["state_name"], info["research_sample_id"])
                            for info in batch.non_tensor_batch["extra_info"])
        if observed != expected:
            raise RuntimeError("TAC native batch differs from the planned single-task membership")

    def commit_batch(self, batch, step, projection, metrics, run_dir):
        report = self.schedule.commit(step, batch.batch["advantages"],
                                      batch.batch["response_mask"], projection)
        report["prompt_count"] = len(set(batch.non_tensor_batch["uid"]))
        report["rollout_count"] = len(batch.non_tensor_batch["uid"])
        report["mean_response_tokens"] = float(batch.batch["response_mask"].sum(-1).float().mean())
        for key, value in report["metrics"].items():
            metrics[f"tac/{key}"] = value
        for arm, count in report["visits"].items():
            metrics[f"tac/visits/{arm}"] = count
        metrics["tac/projection_valid"] = int(report["projection_valid"])
        write_json(Path(run_dir) / "tac_steps" / f"{step:04d}.json", report)


def take_projection(actor_metrics):
    vectors = [v for v in actor_metrics.pop("tac_projected_gradient", ()) if v is not None]
    if len(vectors) != 1:
        raise RuntimeError("TAC expected one globally reduced actor projection from rank zero")
    return vectors[0]
