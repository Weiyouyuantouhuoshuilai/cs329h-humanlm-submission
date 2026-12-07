"""RQ3 configuration only; importing or compiling never starts a cloud job."""
import copy
import math
import re
from ..io import digest
from ..research import H, Q, preset, TASKS
from ..judge_profile import frozen_judges, profile_identity
from ..conditioning_prompt import identity as prompt_identity

# Keep native task order inside each subset; never shrink the reward schema.
GROUPS = {"E1": ("stance", "value", "goal"),
          "E2": ("emotion", "belief", "communication")}
EXPERT_EXPORTS = (25, 75, 125, 175, 200, 276)
DIRECT_STEPS = (0, 25, 75, 125, 175, 200)


def make_config(kind, run_id, *, gpu_ids=None, initial_model=None,
                horizon=None, stop_step=None):
    if kind not in (*GROUPS, "E-R"):
        raise ValueError("RQ3 run must be E1, E2 or E-R")
    config = preset("C", run_id)
    config.update(experiment_family="rq3", design_version="3.0", condition=kind)
    science = config["science"]
    model = copy.deepcopy(initial_model or Q)
    if kind in GROUPS and model not in (Q,H):
        raise ValueError("Select a pinned Q or H expert initialization")
    horizon = horizon if horizon is not None else (276 if kind in GROUPS else 100)
    stop = stop_step if stop_step is not None else (200 if kind in GROUPS else 100)
    science.update(initial_model=model, reference_model=copy.deepcopy(model),
                   active_tasks=list(GROUPS.get(kind, ("response",))),
                   conditioning=kind == "E-R", horizon=horizon,
                   kl_coefficient=0.001, train_temperature=0.8)
    if kind in GROUPS:
        science.pop("conditioning_prompt", None)
    else:
        science["conditioning_prompt"] = prompt_identity()
    config["resources"].update(gpu_ids=list(gpu_ids if gpu_ids is not None else list(range(8))),
                               storage_root="/workspace/humanlm-cache/research/rq3")
    config["execution"].update(stop_step=stop)
    exports = EXPERT_EXPORTS if kind in GROUPS else (25, 50, 75, 100)
    config["checkpoints"] = {"export_steps": sorted({s for s in exports if s <= horizon} | {horizon}),
                             "keep_latest_full": 2}
    validate(config)
    return config


def validate(config):
    s, r, e = (config[k] for k in ("science", "resources", "execution"))
    kind = config.get("condition")
    if config.get("experiment_family") != "rq3" or kind not in (*GROUPS, "E-R"):
        raise ValueError("Not an RQ3 v2 configuration")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}", config.get("run_id", "")):
        raise ValueError("Invalid run ID")
    expected_tasks = list(GROUPS.get(kind, ("response",)))
    if s["active_tasks"] != expected_tasks or s["conditioning"] != (kind == "E-R"):
        raise ValueError("RQ3 task subset/conditioning mismatch")
    if TASKS[-1] != "response" or len(TASKS) != 7:
        raise ValueError("Native seven-task reward schema must remain intact")
    if kind in GROUPS and s["initial_model"] not in (Q,H):
        raise ValueError("Select a pinned Q or H expert initialization")
    if s["reference_model"] != s["initial_model"]:
        raise ValueError("KL reference must be the selected frozen initialization")
    if kind == "E-R" and s.get("conditioning_prompt") != prompt_identity():
        raise ValueError("Use the approved two-stage state guidance")
    if (s["batch_size"], s["group_size"], s["global_mini_trajectories"]) != (32, 4, 16):
        raise ValueError("Expected global batch32 / group4 / mini16")
    for name in ("horizon",):
        if type(s[name]) is not int or s[name] <= 0:
            raise ValueError("Positive integer required: " + name)
    if not math.isfinite(s["learning_rate"]) or s["learning_rate"] <= 0:
        raise ValueError("Positive learning rate required")
    if not math.isfinite(s['kl_coefficient']) or s['kl_coefficient']<0 or not math.isfinite(s['train_temperature']) or s['train_temperature']<0:
        raise ValueError('Finite nonnegative KL coefficient and rollout temperature required')
    from ..training_baseline import runtime_profile
    runtime_profile(s)
    if s["penalty"] is not None:
        raise ValueError("RQ3 uses native reward without added length penalty")
    if s['scheduler']!='constant' or s['warmup_steps']!=0:
        raise ValueError('The shared launcher currently uses constant LR with zero warm-up')
    if s['recipe_revision']!='6a7dbd3f143fc0a9af599ed7a458fc503341f846' or s['verl_revision']!='32705dc135c9a4a06f359361b3d394610ad07e0c':
        raise ValueError('Build the runtime from the pinned official sources')
    if s.get("judge_protocol") != frozen_judges()["protocol_id"] or s.get("judges_sha256") != profile_identity():
        raise ValueError("RQ3 Judge differs from the selected project protocol")
    ids = r["gpu_ids"]
    if not ids or len(ids) != len(set(ids)) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Explicit unique GPU IDs required")
    if 128 % len(ids) or 16 % len(ids) or r["tensor_parallel"] != 1 or r["sequence_parallel"] != 1:
        raise ValueError("GPU partition must preserve the existing DP batch semantics")
    if r["evaluation_backend"] != "modal" or not r["storage_root"].startswith("/workspace/"):
        raise ValueError("Use remote storage and the existing Modal evaluator")
    if e.get("execute") is not False or type(e["stop_step"]) is not int or not 0 < e["stop_step"] <= s["horizon"]:
        raise ValueError("Local configuration is a plan; execution stop must fit the horizon")
    steps = config["checkpoints"]["export_steps"]
    if steps != sorted(set(steps)) or any(type(n) is not int or not 0 < n <= s["horizon"] for n in steps):
        raise ValueError("Invalid checkpoint schedule")
    if config["checkpoints"]["keep_latest_full"] != 2:
        raise ValueError("Keep the latest two complete recovery checkpoints")
    missing = [k for k in ("identity_manifest_sha256", "training_manifest_sha256") if not s[k]]
    if s["conditioning"] and not s["state_cache_sha256"]:
        missing.append("state_cache_sha256")
    return {"valid_plan": True, "execution_ready": False, "missing_assets": missing,
            "science_sha256": digest(s), "resources_sha256": digest(r),
            "rollouts_per_step": 128, "optimizer_updates_per_step": 8,
            "training_prompt_exposures": 32 * e["stop_step"],
            "explicit_group_tasks": expected_tasks, "full_reward_schema": list(TASKS),
            "gpu_profile_status": "arithmetic_only_not_gpu_validated"}


def prefix_configs(config, steps):
    """Execution prefixes share one optimizer/scheduler/science identity."""
    result = {}
    for step in steps:
        c = copy.deepcopy(config)
        c["execution"]["stop_step"] = step
        validate(c)
        result[str(step)] = c
    return result


def exposure_requirements(config, eligible_rows):
    prompts = eligible_rows * len(config["science"]["active_tasks"])
    horizon = config["science"]["horizon"]
    return {"eligible_rows": eligible_rows, "task_prompts": prompts,
            "batches_per_epoch": prompts // 32, "formal_horizon": horizon,
            "supports_formal_horizon": prompts // 32 >= horizon,
            "minimum_rows": math.ceil(32 * horizon / len(config["science"]["active_tasks"]))}
