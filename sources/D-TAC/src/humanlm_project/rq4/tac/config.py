"""TAC state learner uses the frozen J-orig training protocol."""
from pathlib import Path

from humanlm_project.io import digest, read_json
from humanlm_project.research import STATES, TASKS

ARMS = tuple(STATES)
BATCH = 32
GROUP = 4
HORIZON = 276
STOP = 200
WARMUP_ROUNDS = 5
SAMPLE_SEED = 32
PROJECTION_DIM = 4096
PROJECTION_SEED = 3407
PROJECTION_LAYERS = 4
RUN_ID = "rq4-tac-q-native-v1"
ROOT = "/workspace/humanlm-cache/research/rq4-tac-v1"
FAMILY = "rq4-tac"
CONDITION = "TAC-state"
UPSTREAM = "26c4150db34c29255c8ce7c554c983f97f233aae"
SPEC = Path(__file__).resolve().parents[4] / "research/experiments/rq4/tac"
SETTINGS = {
    "upstream": UPSTREAM,
    "sampling_seed": SAMPLE_SEED,
    "warmup_rounds": WARMUP_ROUNDS,
    "lr": 0.3,
    "ucb_coef": 0.2,
    "temperature": 0.85,
    "method": "boltzmann",
    "objective": "adv",
    "initial_distribution": "frequency",
    "transfer": {
        "type": "grad_cosine",
        "beta": 0.2,
        "grad_param_subset": f"last_n_layers:{PROJECTION_LAYERS}",
        "grad_projection_dim": PROJECTION_DIM,
        "grad_projection_seed": PROJECTION_SEED,
        "grad_projection_method": "rademacher_jl",
        "grad_ema_decay": 0.8,
        "grad_compare_frequency": 2,
        "grad_scale_by_log_len": False,
        "grad_normalize_before_ema": True,
        "t_smooth_decay": 0.8,
        "t_cross_method": "minmax",
        "t_cross_std_floor": 0.01,
        "r_normalizer": {"type": "ema_zscore", "ema_decay": 0.8, "warmup_steps": 12},
        "t_normalizer": {"type": "identity", "ema_decay": 0.8, "warmup_steps": 12},
    },
}


def baseline():
    return read_json(SPEC / "jorig-state-baseline.json")


def validate(config):
    science, resources, execution = (config[key] for key in ("science", "resources", "execution"))
    expected = baseline()
    if (config["schema"], config["run_id"], config["condition"]) != (1, RUN_ID, CONDITION):
        raise ValueError("Expected the isolated TAC state learner run")
    if science != {**expected["science"], "tac": SETTINGS}:
        raise ValueError("TAC training science differs from the frozen J-orig state protocol")
    if resources != {**expected["resources"], "storage_root": ROOT}:
        raise ValueError("TAC state learner uses the frozen eight-rank resource layout")
    stop = execution.get("stop_step")
    if execution.get("execute") is not False or type(stop) is not int or not 0 < stop <= HORIZON:
        raise ValueError("Set a valid execution prefix without changing the optimizer horizon")
    return {"valid_plan": True, "execution_ready": False, "unresolved": [], "missing_assets": [],
            "science_sha256": digest(science), "resources_sha256": digest(resources),
            "rollouts_per_step": BATCH * GROUP, "optimizer_updates_per_step": BATCH * GROUP // 16,
            "training_prompt_exposures": stop * BATCH, "explicit_group_tasks": list(ARMS),
            "full_reward_schema": list(TASKS), "gpu_profile_status": "cpu_fsdp_only"}


def sampler_overrides(project, manifest):
    return [
        "data.dataloader_num_workers=0",
        f"data.sampler.class_path={project}/src/humanlm_project/rq4/tac/driver.py",
        "data.sampler.class_name=TACSampler",
        f"++data.research.tac_manifest={manifest}",
    ]
