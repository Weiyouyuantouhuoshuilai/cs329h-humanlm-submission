"""Seven-arm scheduler using D-TAC's controller math and step-report schema."""
from copy import deepcopy
import random

import numpy as np

from humanlm_project.rq4.jtac.config import ARMS
from humanlm_project.rq4.tac._upstream.priority import TransferAwareBandit
from humanlm_project.rq4.tac._upstream.transfer_metrics import GradientCosineMetric
from humanlm_project.rq4.tac.config import BATCH, HORIZON, SAMPLE_SEED, SETTINGS, WARMUP_ROUNDS
from humanlm_project.rq4.tac.controller import observe


def joint_controller():
    # Each arm covers the same underlying rows, so the frequency prior is uniform.
    keys = ("lr", "ucb_coef", "temperature", "method", "objective",
            "initial_distribution", "warmup_rounds", "transfer")
    controller = TransferAwareBandit(
        **{key: SETTINGS[key] for key in keys}, feature=["state_name"],
        dataset=[{"extra_info": {"state_name": arm}} for arm in ARMS],
    )
    controller.set_transfer_metric(
        GradientCosineMetric(controller.transfer_aware_config.transfer, list(ARMS))
    )
    return controller


class JointSchedule:
    """Draw one task per batch and keep a separate no-replacement queue for each task."""
    def __init__(self, rows, identity):
        if rows < BATCH * HORIZON:
            raise ValueError("J-TAC training pool too small for a no-repeat run")
        self.rows = rows
        self.identity = identity
        self.controller = joint_controller()
        self.rng = np.random.default_rng(SAMPLE_SEED)
        self.pools = []
        for arm in range(len(ARMS)):
            order = list(range(rows))
            random.Random(SAMPLE_SEED + arm).shuffle(order)
            self.pools.append(order)
        self.warmup = []
        warmup_rng = random.Random(SAMPLE_SEED)
        for _ in range(WARMUP_ROUNDS):
            arms = list(range(len(ARMS)))
            warmup_rng.shuffle(arms)
            self.warmup.extend(arms)
        self.pending = None
        self.completed = 0
        self.last_valid = {}

    def begin(self):
        """Reserve a batch from the balanced prefix or the current TAC policy."""
        if self.pending is not None or self.completed >= HORIZON:
            raise RuntimeError("J-TAC requested a batch outside the train/commit sequence")
        controller = self.controller
        if self.completed < len(self.warmup):
            arm = self.warmup[self.completed]
            probabilities = [float(i == arm) for i in range(len(ARMS))]
        else:
            probabilities = controller.get_probs(controller.method).tolist()
            arm = int(controller.sample_arms(1, rng=self.rng)[0])
        start = int(controller.arm_visit_counts[arm]) * BATCH
        indices = [arm * self.rows + row for row in self.pools[arm][start:start + BATCH]]
        self.pending = (arm, indices, dict(zip(ARMS, probabilities, strict=True)))
        return indices

    def commit(self, step, advantages, mask, projection):
        """Commit feedback for the selected task before drawing another batch."""
        if self.pending is None or step != self.completed + 1:
            raise RuntimeError("J-TAC sampler and model steps diverged")
        arm, _, probabilities = self.pending
        task = ARMS[arm]
        c = self.controller
        valid = observe(c, task, advantages, mask, projection, step)
        c.record_arm_selected(arm)
        if valid:
            self.last_valid[task] = step
        self.completed = step
        self.pending = None
        visits = dict(zip(ARMS, c.arm_visit_counts.astype(int).tolist(), strict=True))
        return {
            "step": step, "task": task, "warmup": step <= len(self.warmup), "projection_valid": valid,
            "selection_probabilities": probabilities, "visits": visits,
            "cumulative_prompt_exposures": {name: count * BATCH for name, count in visits.items()},
            "gradient_age": {name: step - self.last_valid[name] if name in self.last_valid else None
                             for name in ARMS},
            "metrics": {name: float(value) for name, value in c.get_metrics().items()},
        }

    def state_dict(self):
        if self.pending is not None:
            raise RuntimeError("J-TAC can only checkpoint a fully committed optimizer step")
        return deepcopy({
            "schema": 1, "arms": ARMS, "rows": self.rows, "identity": self.identity,
            "completed": self.completed, "rng": self.rng.bit_generator.state,
            "last_valid": self.last_valid, "controller": self.controller.state_dict(),
        })

    def load_state_dict(self, state):
        if (state.get("schema"), state.get("arms"), state.get("rows"), state.get("identity")) != (
            1, ARMS, self.rows, self.identity,
        ):
            raise ValueError("J-TAC checkpoint task list, dataset or science identity changed")
        completed, c = state["completed"], state["controller"]
        visits = c["arm_visit_counts"]
        valid_arms = set(state["last_valid"])
        if (type(completed) is not int or not 0 <= completed <= HORIZON
                or len(visits) != len(ARMS) or any(v < 0 or int(v) != v for v in visits)
                or completed != sum(visits) or completed != c["curriculum_step"]
                or completed != c["transfer_metric"]["step_count"]
                or valid_arms != set(c["transfer_metric"]["domain_projected_ema"])
                or not valid_arms <= set(ARMS)):
            raise ValueError("J-TAC checkpoint contains inconsistent progress")
        self.controller.load_state_dict(c)
        self.rng.bit_generator.state = state["rng"]
        self.last_valid = dict(state["last_valid"])
        self.completed = completed
        self.pending = None
