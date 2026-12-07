"""Prepare the fixed J-orig validation comparison for J-TAC checkpoints."""
from pathlib import Path
from runpy import run_path

from humanlm_project.io import digest, read_json, write_json
from humanlm_project.rq4.jtac.config import ARMS, RUN_ID, STEPS, baseline

EVAL_TASKS = ("response", *ARMS[:-1])


def checkpoint_tools():
    project = Path(__file__).resolve().parents[4]
    return run_path(str(project / "scripts/checkpoint_export_protection.py"))


def plan(config, recipe):
    frozen = baseline()
    run = Path(config["resources"]["storage_root"]) / "runs" / RUN_ID
    stop = config["execution"]["stop_step"]
    return {
        "split": "validation", "panel": frozen["evaluation_panel"], "tasks": list(EVAL_TASKS),
        "metrics": ["response", *[f"response_states/{arm}" for arm in ARMS[:-1]],
                    *[f"direct_state/{arm}" for arm in ARMS[:-1]]],
        "judge_protocol": config["science"]["judge_protocol"],
        "judge_sha256": config["science"]["judges_sha256"],
        "base_reuse": frozen["assets"]["base_evaluation"],
        "samples_file": str(Path(frozen["assets"]["base_evaluation"]) / "samples.json"),
        "recipe": str(recipe),
        "endpoints": {
            str(step): {"target": f"JTAC{step}", "directory": str(run / "evaluations" / f"JTAC{step}"),
                        "export_verification": str(run / f"export_verification_step_{step}.json")}
            for step in STEPS[1:] if step <= stop
        },
    }


def verify_panel(samples, expected):
    """Check the fixed validation panel's size, content hash, and sample order."""
    if (len(samples) != expected["size"] or digest(samples) != expected["sha256"]
            or digest([row["sample_id"] for row in samples]) != expected["sample_order_sha256"]):
        raise ValueError("J-TAC evaluation requires the exact ordered and scored J-orig 500-example panel")


def pin_committed_checkpoint(run_dir, world_size, step):
    if step not in STEPS[1:-1]:
        return
    run = Path(run_dir)
    if run.name != RUN_ID or (run / "latest_checkpointed_iteration.txt").read_text().strip() != str(step):
        raise RuntimeError("J-TAC evaluation source must be a committed checkpoint from this run")
    config = {"run_id": RUN_ID, "resources": {
        "storage_root": str(run.parent.parent), "gpu_ids": list(range(world_size)),
    }}
    checkpoint_tools()["pin_checkpoint"](config, step, skip_if_exported=True)


def export_endpoint(directory, step, authorization):
    from humanlm_project.research_execution import authorize, pod_only
    from humanlm_project.research_runtime import compile_launch

    config, bindings = (read_json(directory / (name + ".json")) for name in ("config", "bindings"))
    pod_only(bindings["project_root"])
    spec = compile_launch(config, bindings)
    run = Path(config["resources"]["storage_root"]) / "runs" / RUN_ID
    auth = read_json(authorization)
    authorize(auth, action=f"export/{RUN_ID}", identity=spec["authorization_identity"])
    if str(step) not in read_json(directory / "evaluation.json")["endpoints"] or (
        step not in auth["export_steps_by_run"].get(RUN_ID, [])
    ):
        raise PermissionError("J-TAC endpoint is outside the authorized scope")
    return checkpoint_tools()["protected_export"](config, bindings, auth, step, run / f"export_step_{step}")


def prepare_endpoint(directory, step, *, deadline_unix=None):
    """Reuse matching J-orig step-zero scores or prepare a verified J-TAC export."""
    from humanlm_project.research_execution import pod_only
    from humanlm_project.research_jobs import prepare_eval
    from humanlm_project.research_runtime import compile_launch

    config, bindings, assets, evaluation = (read_json(directory / (name + ".json"))
        for name in ("config", "bindings", "assets", "evaluation"))
    project = pod_only(bindings["project_root"])
    spec = compile_launch(config, bindings)
    if evaluation != plan(config, evaluation["recipe"]):
        raise ValueError("Frozen J-TAC evaluation plan changed")
    verify_panel(read_json(evaluation["samples_file"]), evaluation["panel"])
    if step == 0:
        source = Path(evaluation["base_reuse"])
        manifest = read_json(source / "manifest.json")
        if (manifest["protocol"]["panel_sha256"] != evaluation["panel"]["sha256"]
                or manifest["protocol"]["tasks"] != list(EVAL_TASKS)
                or manifest["judges_sha256"] != evaluation["judge_sha256"]
                or any(manifest["model"].get(k) != v for k, v in config["science"]["initial_model"].items())
                or not (source / "scores.jsonl").is_file()):
            raise ValueError("Existing J-orig step-0 scores do not match the frozen J-TAC baseline")
        return {"step": 0, "reused_existing": True, "directory": str(source)}
    if deadline_unix is None:
        raise ValueError("Specify the separately authorized evaluation deadline")
    node = evaluation["endpoints"][str(step)]
    receipt = read_json(node["export_verification"])
    model = receipt["model"]
    if (receipt["status"] != "passed" or model["run_id"] != RUN_ID or model["step"] != step
            or model["source_science_sha256"] != spec["science_sha256"]
            or receipt["model_identity"] != digest(model)):
        raise ValueError("J-TAC endpoint requires its own verified export")
    result = prepare_eval({
        "project_root": str(project), "identity_manifest": assets["identity_manifest"],
        "recipe": evaluation["recipe"], "identity_fix": config["science"]["identity_fix"],
        "samples_file": evaluation["samples_file"], "model": model, "split": evaluation["split"],
        "tasks": evaluation["tasks"], "target": node["target"], "output": node["directory"],
        "deadline_unix": deadline_unix,
    })
    folder = Path(node["directory"])
    write_json(folder / "job.json", {
        "project_root": str(project), "identity_manifest": assets["identity_manifest"],
        "identity_fix": config["science"]["identity_fix"], "recipe": evaluation["recipe"],
        "directory": str(folder), "model_receipt": node["export_verification"],
    })
    return result

