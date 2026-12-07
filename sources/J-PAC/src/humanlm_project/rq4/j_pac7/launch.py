"""Offline planning and authorized same-run training for J-PAC-7."""
import argparse
import hashlib
import json
from pathlib import Path

from humanlm_project.io import digest, read_json, write_json
from humanlm_project.research_runtime import compile_launch, resolve_launch
from humanlm_project.rq4.j_pac7.runtime import ROOT, RUN_ID, build_runtime, verify_runtime
from humanlm_project.rq4.j_pac7.sampling import ARMS, BATCH, EVAL_STEPS, SETTINGS, STOP, WARMUP

SPEC = Path(__file__).resolve().parents[4] / "research/experiments/rq4/j_pac7"
PANEL = "2597e3c7dabc4c1bda7a16023a278a3d627937f032e00786a1492c3ce8243111"


def baseline():
    return read_json(SPEC / "j-orig-control.json")


def settings(project, runtime):
    frozen = baseline()
    cfg = frozen["config"]
    cfg.update(run_id=RUN_ID, experiment_family="rq4-j-pac7")
    cfg["science"]["j_pac7"] = SETTINGS
    cfg["resources"]["storage_root"] = ROOT
    bindings = frozen["bindings"]
    bindings.update(project_root=str(project), runtime_root=str(runtime), checkpoint_keep=1,
                    ray_ports={"head": 19379, "node_manager": 19401, "object_manager": 19402,
                               "dashboard": 19403, "metrics": 19404, "worker_min": 19500, "worker_max": 19699})
    return cfg, bindings, frozen["assets"]


def sampler_path(spec):
    return Path(spec["environment_template"]["HUMANLM_RUN_DIR"]) / "j_pac7_sampler.json"


def freeze_sampler(manifest_path, output):
    """Regenerate the native epoch order and verify its first 50 batches."""
    import torch
    from torchdata.stateful_dataloader import StatefulDataLoader
    from torchdata.stateful_dataloader.sampler import RandomSampler

    proof = baseline()["sampling"]
    manifest_path = Path(manifest_path)
    manifest = read_json(manifest_path)
    if (hashlib.sha256(manifest_path.read_bytes()).hexdigest() != proof["manifest_file_sha256"]
            or tuple(manifest["active_tasks"]) != ARMS or len(manifest["ids"]) != proof["rows"]):
        raise ValueError("Use the exact frozen seven-task J-orig training manifest")
    rows = range(len(manifest["ids"]) * len(ARMS))
    loader = StatefulDataLoader(rows, batch_size=BATCH, num_workers=8, drop_last=False,
                                sampler=RandomSampler(rows, generator=torch.Generator().manual_seed(0)))
    indices = [i for batch in loader for i in batch.tolist()]
    warm = indices[:WARMUP*BATCH]
    actual = [sorted(warm[i:i+BATCH]) for i in range(0, len(warm), BATCH)]
    if (digest(indices), digest(warm), digest(actual)) != (proof["epoch"], proof["ordered"], proof["membership"]):
        raise ValueError("Native J-orig epoch or warm-up fingerprint changed")
    bundle = {"indices": indices, "permutation_sha256": proof["epoch"], "ids_sha256": digest(manifest["ids"]),
              "manifest_sha256": digest(manifest), "seed": SETTINGS["seed"], "version": SETTINGS["version"]}
    output = Path(output)
    if output.is_file() and read_json(output) != bundle:
        raise ValueError("Refuse to replace the sampler identity of an existing run")
    if not output.exists():
        write_json(output, bundle)
    return {"assignments": len(warm), "matched_batches": WARMUP, "permutation_sha256": proof["epoch"]}


def verify_resolved(cfg, bindings, resolved):
    # Both commands execute the same native shell. The isolated patch is gated by RUN_ID.
    """Check that the resolved run retains the native J-orig settings outside sampling."""
    original = baseline()["config"]
    orig_bindings = {**baseline()["bindings"], "project_root": bindings["project_root"],
                     "runtime_root": bindings["runtime_root"]}
    native = resolve_launch(compile_launch(original, orig_bindings))
    data, ref = resolved["data"], native["data"]
    for key in ("algorithm", "actor_rollout_ref", "critic", "reward_model", "reward"):
        if resolved[key] != native[key]:
            raise ValueError(f"J-orig scientific settings drifted: {key}")
    if (data["sampler"]["class_name"] != "JointPACSampler" or data["dataloader_num_workers"] != 0
            or not data["enable_hetero_think"] or not data["apply_chat_template_kwargs"]["enable_thinking"]
            or data["research"]["pac_bundle"] != str(sampler_path(compile_launch(cfg, bindings)))):
        raise ValueError("J-PAC-7 sampler or native heterogeneous thinking did not resolve")
    operational = {"cache_dir", "dataloader_num_workers", "sampler", "research"}
    if {k: v for k, v in data.items() if k not in operational} != {k: v for k,v in ref.items() if k not in operational}:
        raise ValueError("Native dataset/validation configuration changed")
    ignored = {"default_local_dir", "experiment_name", "max_actor_ckpt_to_keep"}
    if ({k: v for k, v in resolved["trainer"].items() if k not in ignored}
            != {k: v for k, v in native["trainer"].items() if k not in ignored}):
        raise ValueError("J-orig trainer settings drifted")


def evaluation_policy(spec):
    return {"run_id": RUN_ID, "science_sha256": spec["science_sha256"], "panel_sha256": PANEL,
            "tasks": list(ARMS), "steps": list(EVAL_STEPS)}


def prepare(directory, project, runtime):
    """Resolve Hydra and write the files used to bind, train, and evaluate this run."""
    verify_runtime(runtime)
    cfg, bindings, assets = settings(project, runtime)
    spec = compile_launch(cfg, bindings)
    resolved = resolve_launch(spec)
    verify_resolved(cfg, bindings, resolved)
    for n, value in (("config", cfg), ("bindings", bindings), ("assets", assets),
                     ("launch", spec), ("resolved", resolved)):
        write_json(directory / f"{n}.json", value)
    actions = {f"{a}/{RUN_ID}": spec["authorization_identity"] for a in ("preflight", "train", "export")}
    actions[f"j-pac7-evaluation/{RUN_ID}"] = digest(evaluation_policy(spec))
    write_json(directory / "scope.json", {"schema": 1, "scope": "humanlm-research-stage", "approved": False,
               "actions": actions, "export_steps_by_run": {RUN_ID: list(EVAL_STEPS[1:])},
               "training_stop_ceiling_by_run": {RUN_ID: STOP}, "evaluation": evaluation_policy(spec)})
    return {"run": RUN_ID, "science_sha256": spec["science_sha256"], "stop": STOP,
            "evaluation_steps": EVAL_STEPS, "authorization": False}


def load_prepared(directory):
    cfg, bindings, assets = (read_json(directory / f"{name}.json") for name in ("config", "bindings", "assets"))
    if (cfg, bindings, assets) != settings(bindings["project_root"], bindings["runtime_root"]):
        raise ValueError("Prepared configuration no longer matches the independent J-PAC-7 run")
    verify_runtime(bindings["runtime_root"])
    return cfg, bindings, assets


def bind(directory):
    from humanlm_project.research_execution import pod_only

    cfg, bindings, _ = load_prepared(directory)
    pod_only(bindings["project_root"])
    spec = compile_launch(cfg, bindings)
    return freeze_sampler(Path(bindings["train_file"]).with_name("manifest.json"), sampler_path(spec))


def run(directory, authorization, resume=None):
    from humanlm_project.research_execution import authorize, checkpoint_receipt, pod_only, run_training
    from humanlm_project.research_preflight import preflight

    cfg, bindings, assets = load_prepared(directory)
    pod_only(bindings["project_root"])
    spec = compile_launch(cfg, bindings, resume=resume)
    auth = read_json(authorization)
    authorize(auth, action=f"train/{RUN_ID}", identity=spec["authorization_identity"])
    proof = None
    if resume:
        cp = Path(resume)
        identity = read_json(cp.parent / "research_run_identity.json")
        if (cp.parent / "latest_checkpointed_iteration.txt").read_text().strip() != cp.name.removeprefix("global_step_"):
            raise ValueError("Resume the latest complete same-run checkpoint")
        proof = checkpoint_receipt(cp, world_size=identity["world_size"], science_sha256=spec["science_sha256"],
                                   runtime_sha256=identity["runtime_sha256"])
    manifest = Path(bindings["train_file"]).with_name("manifest.json")
    freeze_sampler(manifest, sampler_path(spec))
    receipt = preflight(cfg, bindings, auth, model_receipt=read_json(assets["Q_model_receipt"]),
                        identity_manifest=assets["identity_manifest"], training_manifest=manifest,
                        judge_probe_receipt=None, output=directory/"preflight.json", checks_during_training=True)
    return run_training(cfg, bindings, auth, receipt, resume=resume, resume_receipt=proof)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_subparsers(dest="command", required=True)
    build = ops.add_parser("build")
    build.add_argument("--destination", required=True)
    build.add_argument("--verl", required=True)
    build.add_argument("--recipe", required=True)
    prep = ops.add_parser("prepare")
    prep.add_argument("--directory", type=Path, required=True)
    prep.add_argument("--project", type=Path, required=True)
    prep.add_argument("--runtime", type=Path, required=True)
    ops.add_parser("bind").add_argument("--directory", type=Path, required=True)
    train = ops.add_parser("run")
    train.add_argument("--directory", type=Path, required=True)
    train.add_argument("--authorization", type=Path, required=True)
    train.add_argument("--resume")
    ev = ops.add_parser("evaluate")
    ev.add_argument("--directory", type=Path, required=True)
    ev.add_argument("--authorization", type=Path, required=True)
    ev.add_argument("--step", type=int, required=True, choices=EVAL_STEPS)
    args = parser.parse_args(argv)
    if args.command == "build":
        result = str(build_runtime(args.destination, verl_source=args.verl, recipe_checkout=args.recipe))
    elif args.command == "prepare":
        result = prepare(args.directory.resolve(), args.project.resolve(), args.runtime.resolve())
    elif args.command == "bind":
        result = bind(args.directory)
    elif args.command == "run":
        result = run(args.directory, args.authorization, args.resume)
    else:
        from humanlm_project.rq4.j_pac7.evaluate import endpoint
        result = endpoint(args.directory, args.authorization, args.step)
    print(json.dumps(result, ensure_ascii=False))
