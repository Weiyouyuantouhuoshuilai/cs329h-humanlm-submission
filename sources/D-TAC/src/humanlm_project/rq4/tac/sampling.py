"""Exactly one six-state arm per batch, with a checkpointed decision stream."""
from copy import deepcopy
import random

import numpy as np

from humanlm_project.rq4.tac.config import ARMS, BATCH, HORIZON, SAMPLE_SEED, WARMUP_ROUNDS
from humanlm_project.rq4.tac.controller import new_controller, observe


class Schedule:
    def __init__(self, rows, identity):
        # At most HORIZON batches can select any one arm. The frozen panel of
        # eligible training rows is larger, so no pool reset is required.
        if rows < BATCH * HORIZON:
            raise ValueError("TAC training pool too small for a no-repeat run")
        self.rows = rows
        self.identity = identity
        self.controller = new_controller()
        self.rng = np.random.default_rng(SAMPLE_SEED)
        self.pools = []
        for index in range(len(ARMS)):
            order = list(range(rows))
            random.Random(SAMPLE_SEED + index).shuffle(order)
            self.pools.append(order)
        self.warmup = []
        warmup_rng = random.Random(SAMPLE_SEED)
        for _ in range(WARMUP_ROUNDS):
            arms = list(range(len(ARMS)))
            warmup_rng.shuffle(arms)
            self.warmup.extend(arms)
        self.completed = 0
        self.pending = None
        self.selection_probabilities = None
        self.last_valid = {}

    def begin(self):
        if self.pending is not None or self.completed >= HORIZON:
            raise RuntimeError("TAC requested a batch outside the train/commit sequence")
        c = self.controller
        if self.completed < len(self.warmup):
            arm = self.warmup[self.completed]
            probabilities = {task: float(index == arm) for index, task in enumerate(ARMS)}
        else:
            probabilities = dict(zip(ARMS, c.get_probs(c.method).tolist()))
            arm = int(c.sample_arms(1, rng=self.rng)[0])
        self.selection_probabilities = probabilities
        start = int(c.arm_visit_counts[arm]) * BATCH
        rows = [arm * self.rows + row for row in self.pools[arm][start:start + BATCH]]
        self.pending = (arm, rows)
        return rows

    def commit(self, step, advantages, mask, projection):
        if self.pending is None or step != self.completed + 1:
            raise RuntimeError("TAC sampler and model steps diverged")
        arm, _ = self.pending
        task = ARMS[arm]
        valid = observe(self.controller, task, advantages, mask, projection, step)
        self.controller.record_arm_selected(arm)
        if valid:
            self.last_valid[task] = step
        self.completed = step
        self.pending = None
        probabilities = self.selection_probabilities
        self.selection_probabilities = None
        visits = dict(zip(ARMS, self.controller.arm_visit_counts.astype(int).tolist()))
        return {
            "step": step, "task": task, "warmup": step <= len(self.warmup), "projection_valid": valid,
            "selection_probabilities": probabilities,
            "visits": visits,
            "cumulative_prompt_exposures": {name: count * BATCH for name, count in visits.items()},
            "gradient_age": {name: step - self.last_valid[name] if name in self.last_valid else None
                             for name in ARMS},
            "metrics": {name: float(value) for name, value in self.controller.get_metrics().items()},
        }

    def state_dict(self):
        if self.pending is not None:
            raise RuntimeError("TAC can only checkpoint a fully committed optimizer step")
        return deepcopy({"schema": 1, "rows": self.rows, "identity": self.identity,
                         "completed": self.completed, "rng": self.rng.bit_generator.state,
                         "last_valid": self.last_valid, "controller": self.controller.state_dict()})

    def load_state_dict(self, state):
        if (state["schema"], state["rows"], state["identity"]) != (1, self.rows, self.identity):
            raise ValueError("TAC checkpoint dataset or science identity changed")
        completed = state["completed"]
        controller = state["controller"]
        visits = controller["arm_visit_counts"]
        if (type(completed) is not int or not 0 <= completed <= HORIZON
                or completed != controller["curriculum_step"]
                or len(visits) != len(ARMS) or any(v < 0 or int(v) != v for v in visits)
                or completed != sum(visits)
                or completed != controller["transfer_metric"]["step_count"]
                or set(state["last_valid"]) != set(controller["transfer_metric"]["domain_projected_ema"])):
            raise ValueError("TAC checkpoint contains inconsistent progress")
        self.controller.load_state_dict(controller)
        self.rng.bit_generator.state = state["rng"]
        self.last_valid = dict(state["last_valid"])
        self.completed = completed
        self.pending = None
        self.selection_probabilities = None
