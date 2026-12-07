"""D-PAC v1.1. All state belongs to the training driver."""
import copy
import math
import random
import statistics
from collections import Counter, deque

ARMS = ("stance", "emotion", "belief", "value", "goal", "communication")
BATCH = 32
GROUP = 4
WARMUP = 50
WINDOW = 32
STOP = 200
CHECKPOINTS = (25, 50, 75, 125, 175, 200)
EVAL_STEPS = (0, 25, 75, 125, 175, 200)
SETTINGS = {
    "version": "1.1", "warmup": WARMUP, "window": WINDOW, "min_slope_observations": 3,
    "batch_size": BATCH, "group_size": GROUP, "uniform_per_arm": 2, "adaptive_slots": 20,
    "prior_mean": 0.0, "prior_variance": 1.0, "variance_inflation": 0.02,
    "max_quota": None, "progress_epsilon": 1e-9,
}


def step_statistics(groups, arms=ARMS):
    """Each value is four (reward, advantage, has_response_tokens) rows for one UID."""
    result = {}
    for arm in arms:
        candidates = groups.get(arm, [])
        if any(len(group) != GROUP for group in candidates):
            raise ValueError("Every GRPO group must contain four rollouts")
        valid = [group for group in candidates if all(row[2] for row in group)]
        rows = [row for group in valid for row in group]
        if any(not math.isfinite(v) for r, a, _ in rows for v in (r, a)):
            raise ValueError("Nonfinite PAC observation")
        result[arm] = {
            "count": len(candidates),
            "observed": len(valid),
            "reward": statistics.mean(r for r, _, _ in rows) if rows else None,
            "abs_adv": statistics.mean(abs(a) for _, a, _ in rows) if rows else None,
            "zero_variance_rate": (
                sum(len({row[0] for row in group}) == 1 for group in valid) / len(valid)
                if valid else None
            ),
        }
    return result


def _slope(points, first, last):
    if len(points) < SETTINGS["min_slope_observations"]:
        return 0.0
    x = [(step - first) / (last - first) for step, _ in points]
    y = [reward for _, reward in points]
    xmean, ymean = statistics.mean(x), statistics.mean(y)
    return sum((a - xmean) * (b - ymean) for a, b in zip(x, y)) / sum(
        (a - xmean) ** 2 for a in x
    )


class Controller:
    """Keep per-task observations and assign the adaptive share of subsequent GRPO prompt groups."""
    def __init__(self):
        self.history = deque(maxlen=WINDOW)
        self.posterior = {arm: (0.0, 1.0) for arm in ARMS}
        self.completed = 0
        self.last_draws = []

    def allocate(self, rng):
        counts = dict.fromkeys(ARMS, SETTINGS["uniform_per_arm"])
        self.last_draws = []
        for slot in range(SETTINGS["adaptive_slots"]):
            samples = {arm: rng.gauss(self.posterior[arm][0], math.sqrt(self.posterior[arm][1]))
                       for arm in ARMS}
            winner = max(ARMS, key=samples.__getitem__)
            counts[winner] += 1
            self.last_draws.append({"slot": slot, "draws": samples, "winner": winner})
        return counts

    def update(self, step, observations):
        if step != self.completed + 1 or set(observations) != set(ARMS):
            raise ValueError("PAC update must consume the next completed global step")
        if sum(obs["count"] for obs in observations.values()) != BATCH:
            raise ValueError("PAC expects 32 actual prompt groups")
        for obs in observations.values():
            count, observed = obs["count"], obs["observed"]
            values = (obs["reward"], obs["abs_adv"])
            if not 0 <= observed <= count or (
                observed and not all(v is not None and math.isfinite(v) for v in values)
            ) or (not observed and any(v is not None for v in values)):
                raise ValueError("Invalid PAC group evidence")
        self.history.append((step, copy.deepcopy(observations)))
        first = self.history[0][0]
        slopes = {}
        learn = {}
        for arm in ARMS:
            existing = [(s, stats[arm]) for s, stats in self.history if stats[arm]["observed"]]
            learn[arm] = statistics.mean(v["abs_adv"] for _, v in existing) if existing else None
            slopes[arm] = _slope([(s, v["reward"]) for s, v in existing], first, step)
        normalizer = sum(abs(v) for v in slopes.values()) + SETTINGS["progress_epsilon"]
        report = {}
        for arm, (mean, variance) in self.posterior.items():
            progress = slopes[arm] / normalizer
            utility = None if learn[arm] is None else learn[arm] * (1 + progress)
            evidence = observations[arm]["observed"] / (BATCH / len(ARMS))
            precision = 1 / variance + evidence
            new_mean = (mean / variance + evidence * utility) / precision if evidence else mean
            new_variance = 1 / precision + SETTINGS["variance_inflation"]
            self.posterior[arm] = (new_mean, new_variance)
            report[arm] = {
                **observations[arm], "learnability": learn[arm], "slope": slopes[arm],
                "progress": progress, "utility": utility, "evidence": evidence,
                "prior": [mean, variance], "posterior": [new_mean, new_variance],
            }
        self.completed = step
        return report

    def state_dict(self):
        return copy.deepcopy({
            "completed": self.completed, "posterior": self.posterior, "history": list(self.history),
        })

    def load_state_dict(self, state):
        self.completed = state["completed"]
        self.posterior = copy.deepcopy(state["posterior"])
        self.history = deque(copy.deepcopy(state["history"]), maxlen=WINDOW)


class SamplingState:
    """Replay the D-S uniform prefix, then consume the remaining per-task queues."""
    def __init__(self, indices, rows, fingerprint, *, seed):
        if len(indices) != rows * len(ARMS) or set(indices) != set(range(len(indices))):
            raise ValueError("Expected the complete D-S epoch permutation")
        self.rows = rows
        self.fingerprint = fingerprint
        self.prefix = indices[:WARMUP * BATCH]
        self.queues = {arm: [] for arm in ARMS}
        for index in indices[len(self.prefix):]:
            self.queues[self.arm(index)].append(index)
        worst_case = (STOP - WARMUP) * (2 + 20)
        if any(len(queue) < worst_case for queue in self.queues.values()):
            raise ValueError("Insufficient rows for a no-replacement PAC run")
        self.cursors = dict.fromkeys(ARMS, 0)
        self.exposures = dict.fromkeys(ARMS, 0)
        self.uniform = dict.fromkeys(ARMS, 0)
        self.adaptive = dict.fromkeys(ARMS, 0)
        self.controller = Controller()
        self.draw_rng = random.Random(seed)
        self.shuffle_rng = random.Random(seed + 1)
        self.pending = None

    def arm(self, index):
        return ARMS[index // self.rows]

    def next_batch(self):
        if self.pending is not None:
            raise RuntimeError("PAC requested a new batch before committing the previous step")
        step = self.controller.completed + 1
        if step > STOP:
            raise StopIteration
        if step <= WARMUP:
            start = (step - 1) * BATCH
            batch = self.prefix[start:start + BATCH]
        else:
            counts = self.controller.allocate(self.draw_rng)
            batch = []
            for arm, count in counts.items():
                start = self.cursors[arm]
                batch.extend(self.queues[arm][start:start + count])
                self.cursors[arm] += count
            self.shuffle_rng.shuffle(batch)
        if len(batch) != BATCH or len(set(batch)) != BATCH:
            raise ValueError("PAC batch must contain 32 distinct sample-task pairs")
        self.pending = list(batch)
        return batch

    def commit(self, step, observed):
        if self.pending is None:
            raise RuntimeError("No PAC batch awaiting an update")
        allocation = Counter(map(self.arm, self.pending))
        if any(observed[arm]["count"] != allocation[arm] for arm in ARMS):
            raise ValueError("Consumed tasks differ from the planned batch")
        report = self.controller.update(step, observed)
        for arm in ARMS:
            count = allocation[arm]
            uniform = count if step <= WARMUP else SETTINGS["uniform_per_arm"]
            self.exposures[arm] += count
            self.uniform[arm] += uniform
            self.adaptive[arm] += count - uniform
            report[arm].update(
                planned=count, uniform=uniform, adaptive=count - uniform,
                cumulative=self.exposures[arm], cumulative_uniform=self.uniform[arm],
                cumulative_adaptive=self.adaptive[arm],
            )
        self.pending = None
        return report

    def state_dict(self):
        if self.pending is not None:
            raise RuntimeError("Checkpoint requested before PAC step commit")
        return copy.deepcopy({
            "version": SETTINGS["version"], "fingerprint": self.fingerprint,
            "controller": self.controller.state_dict(), "cursors": self.cursors,
            "exposures": self.exposures, "uniform": self.uniform, "adaptive": self.adaptive,
            "draw_rng": self.draw_rng.getstate(), "shuffle_rng": self.shuffle_rng.getstate(),
        })

    def load_state_dict(self, state):
        if state["version"] != SETTINGS["version"] or state["fingerprint"] != self.fingerprint:
            raise ValueError("PAC checkpoint configuration or permutation changed")
        self.controller.load_state_dict(state["controller"])
        for name in ("cursors", "exposures", "uniform", "adaptive"):
            setattr(self, name, copy.deepcopy(state[name]))
        if sum(self.exposures.values()) != self.controller.completed * BATCH:
            raise ValueError("PAC exposure state does not match the checkpoint step")
        self.draw_rng.setstate(state["draw_rng"])
        self.shuffle_rng.setstate(state["shuffle_rng"])
        self.pending = None
