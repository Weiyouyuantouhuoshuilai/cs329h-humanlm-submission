"""Seven-arm PAC controller and no-replacement sampler state."""
import copy
import math
import random
from collections import Counter, deque
from statistics import mean

from humanlm_project.rq4.pac import ARMS as STATES, _slope

ARMS = (*STATES, "response")
BATCH, GROUP, WARMUP, WINDOW, STOP = 32, 4, 50, 32, 200
EVAL_STEPS = (0, 25, 75, 125, 175, 200)
SETTINGS = {
    "version": "j-pac7-v1", "arms": list(ARMS), "seed": 0, "warmup": WARMUP,
    "window": WINDOW, "slope_min_observations": 3, "uniform_slots": 12, "adaptive_slots": 20,
    "rotation": "extra_slots_start_at_step_minus_51_modulo_7", "max_quota": None,
    "prior_mean": 0.0, "prior_variance": 1.0, "variance_inflation": 0.02, "progress_epsilon": 1e-9,
}


def uniform_quota(step):
    """Rotate the five extra uniform slots among the seven tasks after warm-up."""
    offset = (step - WARMUP - 1) % len(ARMS)
    full, extra = divmod(SETTINGS["uniform_slots"], len(ARMS))
    return {arm: full + int((idx - offset) % len(ARMS) < extra) for idx, arm in enumerate(ARMS)}


class Controller:
    """Keep the rolling task statistics and posteriors used for Thompson draws."""
    def __init__(self):
        self.completed = 0
        self.history = deque(maxlen=WINDOW)
        self.posterior = dict.fromkeys(ARMS, (SETTINGS["prior_mean"], SETTINGS["prior_variance"]))
        self.last_draws = []

    def allocate(self, step, rng):
        """Fill the adaptive slots from the last committed step's posteriors."""
        if step != self.completed + 1 or step <= WARMUP:
            raise ValueError("Adaptive allocation must use the last committed step")
        counts = uniform_quota(step)
        self.last_draws = []
        for slot in range(SETTINGS["adaptive_slots"]):
            draws = {arm: rng.gauss(mu, math.sqrt(var)) for arm, (mu, var) in self.posterior.items()}
            winner = max(ARMS, key=draws.__getitem__)
            counts[winner] += 1
            self.last_draws.append({"slot": slot, "draws": draws, "winner": winner})
        return counts

    def update(self, step, observed):
        """Update the posteriors from the completed step's rewards and advantages."""
        if step != self.completed + 1 or set(observed) != set(ARMS):
            raise ValueError("Expected the next seven-task observation")
        self.history.append((step, copy.deepcopy(observed)))
        first = self.history[0][0]
        histories = {arm: [(t, row[arm]) for t, row in self.history if row[arm]["observed"]] for arm in ARMS}
        slopes = {arm: _slope([(t, v["reward"]) for t, v in points], first, step)
                  for arm, points in histories.items()}
        scale = sum(map(abs, slopes.values())) + SETTINGS["progress_epsilon"]
        report = {}
        for arm in ARMS:
            prior_mean, variance = self.posterior[arm]
            learnability = mean(v["abs_adv"] for _, v in histories[arm]) if histories[arm] else None
            progress = slopes[arm] / scale
            utility = learnability * (1 + progress) if learnability is not None else None
            evidence = observed[arm]["observed"] / (BATCH / len(ARMS))
            precision = 1 / variance + evidence
            posterior_mean = (prior_mean / variance + evidence * utility) / precision if evidence else prior_mean
            self.posterior[arm] = (posterior_mean, 1 / precision + SETTINGS["variance_inflation"])
            report[arm] = {**observed[arm], "learnability": learnability, "slope": slopes[arm],
                           "progress": progress, "utility": utility, "evidence": evidence,
                           "prior": [prior_mean, variance], "posterior": list(self.posterior[arm])}
        self.completed = step
        return report


class SamplingState:
    """Track the frozen native prefix, per-task queues, and both random streams."""
    def __init__(self, indices, rows, fingerprint, *, seed):
        if len(indices) != rows * len(ARMS) or set(indices) != set(range(len(indices))):
            raise ValueError("Expected the full native seven-task permutation")
        self.rows = rows
        self.fingerprint = fingerprint
        self.prefix = indices[:WARMUP * BATCH]
        self.queues = {arm: [] for arm in ARMS}
        for idx in indices[len(self.prefix):]:
            self.queues[self.arm(idx)].append(idx)
        if any(len(queue) < (STOP - WARMUP) * (2 + SETTINGS["adaptive_slots"])
               for queue in self.queues.values()):
            raise ValueError("Insufficient rows for no-replacement sampling")
        self.cursors = dict.fromkeys(ARMS, 0)
        self.exposures = dict.fromkeys(ARMS, 0)
        self.uniform = dict.fromkeys(ARMS, 0)
        self.adaptive = dict.fromkeys(ARMS, 0)
        self.controller = Controller()
        self.draw_rng = random.Random(seed)
        self.shuffle_rng = random.Random(seed + 1)
        self.pending = None

    def arm(self, idx):
        return ARMS[idx // self.rows]

    def next_batch(self):
        """Take the next native batch or draw from the remaining task queues."""
        if self.pending is not None:
            raise RuntimeError("Cannot sample before the preceding actor update is committed")
        step = self.controller.completed + 1
        if step > STOP:
            raise StopIteration
        if step <= WARMUP:
            start = (step - 1) * BATCH
            batch = self.prefix[start:start + BATCH]
        else:
            batch = []
            for arm, count in self.controller.allocate(step, self.draw_rng).items():
                start = self.cursors[arm]
                batch.extend(self.queues[arm][start:start + count])
                self.cursors[arm] += count
            self.shuffle_rng.shuffle(batch)
        if len(batch) != BATCH or len(set(batch)) != BATCH:
            raise ValueError("Expected 32 unique sample-task pairs")
        self.pending = batch.copy()
        return batch

    def commit(self, step, observed):
        """Record feedback for the outstanding batch and advance the step."""
        if self.pending is None or step != self.controller.completed + 1 or set(observed) != set(ARMS):
            raise RuntimeError("Expected one observation for the outstanding global step")
        counts = Counter(map(self.arm, self.pending))
        for arm in ARMS:
            obs = observed[arm]
            if obs["count"] != counts[arm] or not 0 <= obs["observed"] <= obs["count"]:
                raise ValueError("Observed groups differ from the sampled groups")
            values = (obs["reward"], obs["abs_adv"])
            if (obs["observed"] and not all(v is not None and math.isfinite(v) for v in values)
                    or not obs["observed"] and any(v is not None for v in values)):
                raise ValueError("Invalid PAC statistics")
        floor = counts if step <= WARMUP else uniform_quota(step)
        report = self.controller.update(step, observed)
        for arm in ARMS:
            actual = counts[arm]
            uniform = floor[arm]
            self.exposures[arm] += actual
            self.uniform[arm] += uniform
            self.adaptive[arm] += actual - uniform
            report[arm].update(planned=actual, uniform=uniform, adaptive=actual - uniform,
                               cumulative=self.exposures[arm], cumulative_uniform=self.uniform[arm],
                               cumulative_adaptive=self.adaptive[arm])
        self.pending = None
        return report

    def state_dict(self):
        if self.pending is not None:
            raise RuntimeError("Commit PAC statistics before saving the loader")
        return copy.deepcopy({
            "version": SETTINGS["version"], "fingerprint": self.fingerprint,
            "completed": self.controller.completed, "posterior": self.controller.posterior,
            "history": list(self.controller.history), "cursors": self.cursors,
            "exposures": self.exposures, "uniform": self.uniform, "adaptive": self.adaptive,
            "draw_rng": self.draw_rng.getstate(), "shuffle_rng": self.shuffle_rng.getstate(),
        })

    def load_state_dict(self, state):
        if state["version"] != SETTINGS["version"] or state["fingerprint"] != self.fingerprint:
            raise ValueError("Sampler checkpoint belongs to a different run or permutation")
        step = state["completed"]
        self.controller.completed = step
        self.controller.history = deque(copy.deepcopy(state["history"]), maxlen=WINDOW)
        self.controller.posterior = copy.deepcopy(state["posterior"])
        self.controller.last_draws = []
        for key in ("cursors", "exposures", "uniform", "adaptive"):
            setattr(self, key, copy.deepcopy(state[key]))
        if (sum(self.exposures.values()) != step * BATCH
                or sum(self.cursors.values()) != max(0, step - WARMUP) * BATCH
                or any(self.uniform[a] + self.adaptive[a] != self.exposures[a] for a in ARMS)):
            raise ValueError("Sampler checkpoint exposure counts differ from its step")
        self.draw_rng.setstate(state["draw_rng"])
        self.shuffle_rng.setstate(state["shuffle_rng"])
        self.pending = None
