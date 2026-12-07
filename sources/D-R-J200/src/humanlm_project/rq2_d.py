"""D preparation only: reuse the native trainer/jobs, never start cloud work here."""
import argparse
import copy
import json
import re
from pathlib import Path

from .conditioning_prompt import identity as conditioning_identity
from .io import digest, read_json, write_json
from .research import Q, STATES, TASKS, preset

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / "research/experiments/rq2/d"


def judges():
    return read_json(DIRECTORY / "judges.json")


def configuration(stage, run_id):
    """Only the predictor's initialization/horizon have been selected by the user."""
    if stage not in ("state", "response"):
        raise ValueError("Choose state or response")
    cfg = preset("J-fix" if stage == "state" else "C", run_id)
    cfg.update(experiment_family="rq2-D", condition="D-" + stage)
    s = cfg["science"]
    s.update(judge_protocol=judges()["protocol_id"], judges_sha256=digest(judges()), identity_fix=False)
    if stage == "state":
        s["active_tasks"] = list(STATES)
        cfg["execution"]["stop_step"] = 276
    else:
        s.update(initial_model=None, reference_model=None, horizon=None)
        cfg["execution"]["stop_step"] = None
        cfg["response_selection"] = {
            "initialization": None, "choices": ["C-50", "C-100", "Q", "J-200"],
            "optimizer_policy": None,
        }
    return cfg


def select_response(cfg, initialization, steps, *, optimizer_policy, reference_policy, export_receipt=None):
    """An explicit later choice, not a new default or a request to run training."""
    if cfg.get("condition") != "D-response":
        raise ValueError("Expected a D response draft")
    if initialization not in ("C-50", "C-100", "Q", "J-200"):
        raise ValueError("Unknown response initialization")
    if optimizer_policy != "fresh":
        raise ValueError("Current backend supports weights-only fresh optimizer; cross-run optimizer inheritance is not implemented")
    if reference_policy != "same-initialization":
        raise ValueError("Current backend uses the selected initial weights as KL reference")
    if type(steps) is not int or steps < 4:
        raise ValueError("Explicit response horizon >=4 required by the shared freeze helper")
    result = copy.deepcopy(cfg)
    if initialization == "Q":
        model = copy.deepcopy(Q)
    else:
        if not export_receipt or export_receipt.get("status") != "passed":
            raise ValueError("Supply the selected training export receipt")
        model = copy.deepcopy(export_receipt["model"])
        if model.get("kind") != "training_export" or model.get("step") != int(initialization.split("-")[1]):
            raise ValueError("Selected export step does not match the export")
        if export_receipt.get("model_identity") != digest(model) or model.get("weights_manifest_sha256") != digest(export_receipt.get("files", {})):
            raise ValueError("Export metadata identity mismatch")
    result["science"].update(initial_model=model, reference_model=copy.deepcopy(model), horizon=steps)
    result["execution"]["stop_step"] = steps
    result["response_selection"].update(initialization=initialization, optimizer_policy=optimizer_policy)
    return result


def validate(cfg, *, require_complete=True):
    """Validate the D predictor or responder configuration and its branch-specific data bindings."""
    if cfg.get("schema") != 1 or cfg.get("experiment_family") != "rq2-D" or cfg.get("condition") not in ("D-state", "D-response"):
        raise ValueError("Expected a D configuration")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}", cfg.get("run_id", "")):
        raise ValueError("Unsafe run ID")
    state = cfg["condition"] == "D-state"
    s, r, e = (cfg[k] for k in ("science", "resources", "execution"))
    baseline = preset("J-fix" if state else "C", "d-defaults")["science"]
    from .training_baseline import runtime_profile
    runtime_profile(s)
    # Reuse the existing science settings; D changes task routing and initialization.
    for key in ("recipe_revision", "verl_revision", "batch_size", "group_size",
                "global_mini_trajectories", "seed", "learning_rate", "warmup_steps",
                "scheduler", "engine_max_tokens", "penalty"):
        if s.get(key) != baseline[key]:
            raise ValueError("D setting differs from the agreed defaults: " + key)
    if s["active_tasks"] != list(STATES if state else ("response",)) or s["conditioning"] is not (not state):
        raise ValueError("D task/conditioning routing mismatch")
    if s.get("judge_protocol") != judges()["protocol_id"] or s.get("judges_sha256") != digest(judges()):
        raise ValueError("D Judge snapshot differs")
    if not state and s.get("conditioning_prompt") != conditioning_identity():
        raise ValueError("Use the approved B/C/D conditioning suffix")
    unresolved = [k for k in ("initial_model", "reference_model", "horizon") if s.get(k) is None]
    if not state:
        unresolved += ["response_selection." + k for k in ("initialization", "optimizer_policy")
                       if cfg.get("response_selection", {}).get(k) is None]
    if state and (s["initial_model"] != Q or s["reference_model"] != Q or s["horizon"] != 276):
        raise ValueError("D predictor is Q-initialized, six-state, 276 steps")
    if unresolved and require_complete:
        raise ValueError("Response choices still pending: " + ", ".join(unresolved))
    if not unresolved:
        if type(s["horizon"]) is not int or s["horizon"] < 4:
            raise ValueError("Explicit horizon >=4 required")
        if s["reference_model"] != s["initial_model"]:
            raise ValueError("Separate KL reference is not implemented in the shared launcher")
        if not state:
            selection = cfg["response_selection"]
            if selection["initialization"] not in ("C-50", "C-100", "Q", "J-200") or selection["optimizer_policy"] != "fresh":
                raise ValueError("Choose a supported response initialization and optimizer policy")
            model = s["initial_model"]
            if selection["initialization"] == "Q":
                if model != Q: raise ValueError("Q response initialization differs")
            elif model.get("kind") != "training_export" or model.get("step") != int(selection["initialization"].split("-")[1]):
                raise ValueError("C response initialization differs")
        if type(e.get("stop_step")) is not int or not 0 < e["stop_step"] <= s["horizon"]:
            raise ValueError("Execution stop outside horizon")
    ids = r["gpu_ids"]
    if not ids or any(type(i) is not int or i < 0 for i in ids) or len(ids) != len(set(ids)) or 128 % len(ids) or 16 % len(ids):
        raise ValueError("GPU allocation must partition rollout128 and mini16")
    if r["tensor_parallel"] != 1 or r["sequence_parallel"] != 1:
        raise ValueError("Current shared DP launcher uses TP1/SP1")
    if r["evaluation_backend"] != "modal" or not r["storage_root"].startswith("/workspace/") or e.get("execute") is not False:
        raise ValueError("Keep payloads remote; local configuration cannot authorize execution")
    missing = [k for k in ("identity_manifest_sha256", "training_manifest_sha256") if not s.get(k)]
    if not state and not s.get("state_cache_sha256"): missing.append("state_cache_sha256")
    return {"valid_plan": True, "execution_ready": False, "unresolved": unresolved,
            "missing_assets": missing, "science_sha256": digest(s), "resources_sha256": digest(r),
            "rollouts_per_step": 128, "optimizer_updates_per_step": 8,
            "training_prompt_exposures": 32 * e["stop_step"] if not unresolved else None,
            "explicit_group_tasks": s["active_tasks"], "full_reward_schema": list(TASKS),
            "gpu_profile_status": "arithmetic_only_not_gpu_validated"}


def _plan(assets, workflow_id):
    from .research_workflow import source_manifest
    for key in ("project_root", "storage_root", "workflow_root"):
        if not assets[key].startswith("/workspace/") or ".." in Path(assets[key]).parts:
            raise ValueError("D payloads and execution paths stay on Pod")
    return {"schema": 1, "workflow_id": workflow_id, "workflow_root": assets["workflow_root"],
            "spec": {"judges_sha256": digest(judges()), "split": "validation",
                     "conditioning_prompt_status": "approved_20261202"},
            "assets": copy.deepcopy(assets), "nodes": [], "paid_execution_authorized": False,
            "source_manifest": source_manifest(ROOT)}


def _add(plan, name, command, job, deps=(), gpu_ids=(), expect=None):
    from .research_workflow import PAID, references
    assets = plan["assets"]
    base = {k: assets[k] for k in ("project_root", "identity_manifest", "recipe")}
    base["identity_fix"] = False
    plan["nodes"].append({"id": name, "command": command, "job": {**base, **job},
                          "depends_on": sorted(set(deps) | set(references(job))),
                          "paid": command in PAID, "gpu_ids": list(gpu_ids), "expect": expect or {}})
    return name


def predictor_plan(cfg, assets, bindings, stops=None):
    """Full J-fix source subset, six tasks; no new standalone probe or extra pool."""
    from .research_runtime import compile_launch
    from .research_workflow import ref, validate_graph
    validate(cfg)
    if cfg["condition"] != "D-state": raise ValueError("Expected predictor config")
    stops = [276] if stops is None else stops
    if not stops or stops != sorted(set(stops)) or stops[0] < 4 or stops[-1] != 276:
        raise ValueError("Explicit continuation stops must end at276")
    root, run = assets["storage_root"], cfg["run_id"]
    cfg = copy.deepcopy(cfg); cfg["resources"]["storage_root"] = root
    plan = _plan(assets, run)
    data, frozen = root + "/data/" + run, root + "/frozen/" + run
    binding = copy.deepcopy(bindings)
    binding.update(project_root=assets["project_root"], model_path=assets["Q_model_path"],
                   train_file=data + "/train.parquet", val_file=data + "/validation" + str(bindings["validation_size"]) + ".parquet")
    compile_launch(cfg, binding)
    prepared = _add(plan, "d-state-data", "prepare-training", {
        "samples_file": assets["predictor_train_samples"], "source_manifest_file": assets["predictor_train_source_manifest"],
        "validation_samples_file": assets["validation_samples"], "validation_size": binding["validation_size"],
        "active_tasks": list(STATES), "conditioning": False, "output": data})
    freeze = _add(plan, "d-state-freeze", "freeze-training", {
        "config": cfg, "bindings": binding, "training_manifest": data + "/manifest.json",
        "checkpoints": sorted({2, 3, *stops}), "output": frozen}, [prepared])
    # The shared freezer emits2/3 metadata; no2/3 training/probe is scheduled.
    receipt = root + "/runs/" + run + "/preflight.json"
    previous = _add(plan, "d-state-preflight", "preflight", {
        "config_file": ref(freeze, "config_files/" + str(stops[0])), "bindings_file": ref(freeze, "bindings_file"),
        "model_receipt": assets["Q_model_receipt"], "training_manifest": data + "/manifest.json",
        "checks_during_training": True, "output": receipt}, [freeze], cfg["resources"]["gpu_ids"])
    previous_step = None
    for step in stops:
        job = {"config_file": ref(freeze, "config_files/" + str(step)), "bindings_file": ref(freeze, "bindings_file"), "asset_receipt": receipt}
        if previous_step is not None:
            job.update(resume=root + "/runs/" + run + "/global_step_" + str(previous_step),
                       resume_receipt=assets["workflow_root"] + "/receipts/d-state-train-" + str(previous_step) + ".result.json")
        trained = _add(plan, "d-state-train-" + str(step), "train", job, [previous], cfg["resources"]["gpu_ids"], {"/step": step})
        previous = _add(plan, "d-state-export-" + str(step), "export", {
            "config_file": ref(freeze, "config_files/" + str(step)), "bindings_file": ref(freeze, "bindings_file"),
            "step": step, "output": root + "/runs/" + run + "/export_step_" + str(step)}, [trained])
        previous_step = step
    validate_graph(plan)
    return plan


def cache_plan(assets, predictor_receipt, predictor_receipt_file, *, workflow_id="rq2-d-cache"):
    """Use one frozen predictor; validation generations serve both D scoring and cache."""
    from .research_workflow import ref, validate_graph
    if predictor_receipt.get("status") != "passed" or predictor_receipt.get("model_identity") != digest(predictor_receipt["model"]):
        raise ValueError("Use a verified predictor export")
    model = copy.deepcopy(predictor_receipt["model"])
    if model.get("step") != 276: raise ValueError("Selected D predictor endpoint is276")
    plan = _plan(assets, workflow_id)
    for split, samples in (("train", assets["response_train_samples"]), ("validation", assets["validation_samples"])):
        label = "d-cache-" + split
        directory = assets["storage_root"] + "/evaluations/" + label
        prepared = _add(plan, label + "-prepare", "prepare-eval", {
            "samples_file": samples, "model": model, "split": split, "tasks": list(STATES),
            "target": label, "deadline_unix": assets["deadline_unix"], "output": directory})
        submit = _add(plan, label + "-submit", "submit", {"directory": directory, "model_receipt": predictor_receipt_file}, [prepared])
        collect = _add(plan, label + "-collect", "collect", {"directory": directory}, [submit])
        _add(plan, label, "build-cache", {
            "samples_file": samples, "requests_file": directory + "/generation_requests.jsonl",
            "generations_file": directory + "/generations.jsonl", "manifest_file": directory + "/manifest.json",
            "split": split, "predictor": {k: v for k, v in model.items() if k != "path"},
            "expected_protocol": ref(prepared, "cache_protocol"), "require_complete": True,
            "output": assets["storage_root"] + "/caches/" + label + ".json"}, [collect])
        if split == "validation":
            _add(plan, label + "-score", "score", {"directory": directory}, [collect])
    validate_graph(plan)
    return plan


def response_plan(cfg, assets, bindings):
    """Build shared C-style jobs after the response choices/cache receipts exist."""
    from .research_runtime import compile_launch
    from .research_workflow import ref, validate_graph
    validate(cfg)
    if cfg["condition"] != "D-response": raise ValueError("Expected response configuration")
    for key in ("expected_train_cache", "expected_validation_cache"):
        if not assets.get(key): raise ValueError("Bind the real frozen cache receipt: " + key)
    if assets["expected_train_cache"]["predictor"] != assets["expected_validation_cache"]["predictor"]:
        raise ValueError("Train and validation must use the same frozen predictor")
    cfg = copy.deepcopy(cfg)
    root, run, horizon = assets["storage_root"], cfg["run_id"], cfg["science"]["horizon"]
    cfg["resources"]["storage_root"] = root
    plan = _plan(assets, run)
    model = copy.deepcopy(cfg["science"]["initial_model"])
    if "path" not in model: model["path"] = assets["Q_model_path"]
    model_receipt = assets["Q_model_receipt"] if cfg["response_selection"]["initialization"] == "Q" else assets["response_model_receipt"]
    train_cache, val_cache = assets["train_cache_file"], assets["validation_cache_file"]
    data, panel = root + "/data/" + run, root + "/panels/" + run
    train_elig = _add(plan, "d-response-train-panel", "prepare-eligibility", {
        "samples_file": assets["response_train_samples"], "cache_file": train_cache,
        "expected_cache": assets["expected_train_cache"], "model_path": model["path"], "output": panel + "-train.json"})
    val_job = {"samples_file": assets["validation_samples"], "cache_file": val_cache,
               "expected_cache": assets["expected_validation_cache"], "model": model,
               "split": "validation", "target": "d-response-panel", "output": panel + "-validation.json"}
    if assets.get("C_validation_eligibility_file"):
        val_job["parent_eligibility_file"] = assets["C_validation_eligibility_file"]
    val_elig = _add(plan, "d-response-validation-panel", "prepare-eval-eligibility", val_job)
    prepared = _add(plan, "d-response-data", "prepare-training", {
        "samples_file": assets["response_train_samples"], "source_manifest_file": assets["response_train_source_manifest"],
        "validation_samples_file": assets["validation_samples"], "validation_size": bindings["validation_size"],
        "eligibility_file": panel + "-train.json", "validation_eligibility_file": panel + "-validation.json",
        "active_tasks": ["response"], "conditioning": True, "cache_file": train_cache,
        "expected_cache": assets["expected_train_cache"], "validation_cache_file": val_cache,
        "expected_validation_cache": assets["expected_validation_cache"], "output": data}, [train_elig, val_elig])
    binding = copy.deepcopy(bindings)
    binding.update(project_root=assets["project_root"], model_path=model["path"], train_file=data + "/train.parquet",
                   val_file=data + "/validation" + str(bindings["validation_size"]) + ".parquet")
    compile_launch(cfg, binding)
    frozen = _add(plan, "d-response-freeze", "freeze-training", {
        "config": cfg, "bindings": binding, "training_manifest": data + "/manifest.json", "cache_file": train_cache,
        "checkpoints": [2, 3, horizon], "output": root + "/frozen/" + run}, [prepared])

    def endpoint(label, endpoint_model, receipt_file, deps):
        directory = root + "/evaluations/" + run + "-" + label
        prepare = _add(plan, label + "-prepare", "prepare-eval", {
            "samples_file": assets["validation_samples"], "model": endpoint_model, "split": "validation",
            "tasks": ["response"], "target": run + "-" + label, "deadline_unix": assets["deadline_unix"],
            "cache_file": val_cache, "expected_cache": assets["expected_validation_cache"],
            "conditioning_prompt": cfg["science"]["conditioning_prompt"],
            "eligibility_file": panel + "-validation.json", "output": directory}, [val_elig, *deps])
        submit = _add(plan, label + "-submit", "submit", {"directory": directory, "model_receipt": receipt_file}, [prepare])
        collect = _add(plan, label + "-collect", "collect", {"directory": directory}, [submit])
        return _add(plan, label + "-score", "score", {"directory": directory}, [collect])

    step0 = endpoint("d-response-initial", model, model_receipt, [])
    preflight_path = root + "/runs/" + run + "/preflight.json"
    preflight = _add(plan, "d-response-preflight", "preflight", {
        "config_file": ref(frozen, "config_files/" + str(horizon)), "bindings_file": ref(frozen, "bindings_file"),
        "model_receipt": model_receipt, "training_manifest": data + "/manifest.json",
        "checks_during_training": True, "output": preflight_path}, [frozen], cfg["resources"]["gpu_ids"])
    trained = _add(plan, "d-response-train", "train", {
        "config_file": ref(frozen, "config_files/" + str(horizon)), "bindings_file": ref(frozen, "bindings_file"),
        "asset_receipt": preflight_path}, [preflight, step0], cfg["resources"]["gpu_ids"], {"/step": horizon})
    exported = _add(plan, "d-response-export", "export", {
        "config_file": ref(frozen, "config_files/" + str(horizon)), "bindings_file": ref(frozen, "bindings_file"),
        "step": horizon, "output": root + "/runs/" + run + "/export_step_" + str(horizon)}, [trained])
    endpoint("d-response-final", ref(exported, "model"),
             root + "/runs/" + run + "/export_verification_step_" + str(horizon) + ".json", [exported])
    validate_graph(plan)
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["describe", "plan-predictor", "plan-cache", "select-response", "plan-response"])
    parser.add_argument("--config"); parser.add_argument("--assets"); parser.add_argument("--bindings")
    parser.add_argument("--output"); parser.add_argument("--predictor-receipt")
    parser.add_argument("--initialization", choices=["C-50", "C-100", "Q", "J-200"])
    parser.add_argument("--steps", type=int); parser.add_argument("--optimizer-policy", choices=["fresh"])
    parser.add_argument("--reference-policy", choices=["same-initialization"])
    parser.add_argument("--C-export-receipt")
    args = parser.parse_args(argv)
    if args.command == "describe":
        result = validate(read_json(args.config), require_complete=False)
    elif args.command == "select-response":
        if not all((args.config, args.initialization, args.steps, args.optimizer_policy, args.reference_policy, args.output)):
            parser.error("Select initialization, steps, optimizer-policy and reference-policy explicitly; provide config/output")
        result = select_response(read_json(args.config), args.initialization, args.steps,
                                 optimizer_policy=args.optimizer_policy,
                                 reference_policy=args.reference_policy,
                                 export_receipt=read_json(args.C_export_receipt) if args.C_export_receipt else None)
        validate(result); write_json(args.output, result)
        result = {"config": args.output, "paid_calls": 0}
    else:
        from .research_workflow import write_bundle
        if not args.assets or not args.output: parser.error("Provide assets and a new output bundle directory")
        if args.command in ("plan-predictor", "plan-response"):
            if not args.config or not args.bindings: parser.error("Provide config and bindings")
            builder = predictor_plan if args.command == "plan-predictor" else response_plan
            plan = builder(read_json(args.config), read_json(args.assets), read_json(args.bindings))
        else:
            if not args.predictor_receipt: parser.error("Provide predictor export receipt")
            plan = cache_plan(read_json(args.assets), read_json(args.predictor_receipt), args.predictor_receipt)
        result = write_bundle(plan, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
