"""VERL sampler adapter for the native seven-task StateDataset."""
from collections import Counter

from humanlm_project.io import digest, read_json
from humanlm_project.rq4.jtac.config import ARMS, RUN_ID, baseline
from humanlm_project.rq4.jtac.sampling import JointSchedule
from humanlm_project.rq4.tac.driver import TACSampler


class JointTACSampler(TACSampler):
    # Inherit batch verification, rollout-count checks and telemetry emission.
    def __init__(self, data_source, data_config):
        frozen = baseline()
        expected = frozen["science"]["training_manifest_sha256"]
        manifest = read_json(data_config.research.tac_manifest)
        self.ids = tuple(info["research_sample_id"] for info in data_source.dataframe["extra_info"])
        if (digest(manifest) != expected or tuple(manifest["ids"]) != self.ids
                or tuple(manifest["active_tasks"]) != ARMS or tuple(data_source.state_names) != ARMS
                or not data_source.is_train or data_source._original_len != len(self.ids)
                or len(data_source) != len(ARMS) * len(self.ids)):
            raise ValueError("J-TAC dataset differs from the frozen native J-orig task pool")
        self.schedule = JointSchedule(
            len(self.ids), digest({"run_id": RUN_ID, "science": frozen["science"], "tac": frozen["tac"]}),
        )
        self.current = iter(())

    def _expected(self, step):
        if self.schedule.pending is None or self.schedule.completed + 1 != step:
            raise RuntimeError("J-TAC loader and model steps differ. Restore the full checkpoint.")
        arm, indices, _ = self.schedule.pending
        return Counter((ARMS[arm], self.ids[i % len(self.ids)]) for i in indices)
