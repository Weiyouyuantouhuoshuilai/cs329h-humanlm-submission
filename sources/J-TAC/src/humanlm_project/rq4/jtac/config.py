"""Bind J-TAC to the archived J-orig data and the D-TAC curriculum recipe."""
from pathlib import Path

from humanlm_project.io import digest, read_json
from humanlm_project.research import TASKS
from humanlm_project.rq4.tac.config import BATCH, GROUP, HORIZON, SETTINGS, STOP

ARMS = tuple(TASKS)
FAMILY = "rq4-jtac"
CONDITION = "J-TAC"
RUN_ID = "rq4-jtac-q-native-v1"
ROOT = "/workspace/humanlm-cache/research/rq4-jtac-v1"
STEPS = (0, 25, 75, 125, 175, 200)
SPEC = Path(__file__).resolve().parents[4] / "research/experiments/rq4/jtac"


def baseline():
    return read_json(SPEC / "jorig-baseline.json")


def validate(config):
    frozen = baseline()
    science, resources, execution = (config[key] for key in ("science", "resources", "execution"))
    if (config["schema"], config["run_id"], config["condition"]) != (1, RUN_ID, CONDITION):
        raise ValueError("Expected the isolated J-TAC run")
    if (frozen["tac"] != SETTINGS or science != {**frozen["science"], "tac": frozen["tac"]}
            or science["active_tasks"] != list(ARMS)
            or resources != {**frozen["resources"], "storage_root": ROOT}):
        raise ValueError("J-TAC must match the frozen J-orig science and D-TAC curriculum settings")
    stop = execution.get("stop_step")
    if execution.get("execute") is not False or type(stop) is not int or not 0 < stop <= STOP:
        raise ValueError("J-TAC supports a prefix of its 200-step run with the same optimizer horizon")
    return {
        "valid_plan": True, "execution_ready": False, "unresolved": [], "missing_assets": [],
        "science_sha256": digest(science), "resources_sha256": digest(resources),
        "rollouts_per_step": BATCH * GROUP, "optimizer_updates_per_step": BATCH * GROUP // 16,
        "training_prompt_exposures": stop * BATCH, "explicit_group_tasks": list(ARMS),
        "full_reward_schema": list(ARMS), "gpu_profile_status": "pending_actual_J-TAC_training",
    }


def sampler_overrides(project, manifest):
    return [
        "data.dataloader_num_workers=0",
        f"data.sampler.class_path={project}/src/humanlm_project/rq4/jtac/driver.py",
        "data.sampler.class_name=JointTACSampler",
        f"++data.research.tac_manifest={manifest}",
    ]
