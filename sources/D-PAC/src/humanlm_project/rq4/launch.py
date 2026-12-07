"""Build, bind and run the one D-PAC v1.1 training entry point."""
import argparse
import hashlib
import json
from pathlib import Path

from humanlm_project.io import digest, read_json, write_json
from humanlm_project.research_runtime import compile_launch, resolve_launch
from humanlm_project.rq4.pac import BATCH, EVAL_STEPS, SETTINGS, STOP, WARMUP

SPEC = Path(__file__).resolve().parents[3] / "research/experiments/rq4"
RUN_ID = "rq4-dpac-q-native-v11"
ROOT = "/workspace/humanlm-cache/research/rq4-dpac-v11"


def settings(directory, *, project=None, runtime=None):
    seed = read_json(SPEC / "d-s-control.json")
    frozen, bindings, assets = seed["config"], seed["bindings"], seed["assets"]
    frozen["run_id"] = RUN_ID
    frozen["resources"]["storage_root"] = ROOT
    frozen["science"]["dpac"] = SETTINGS
    project = str(project or SPEC.parents[2])
    bindings.update(
        project_root=project,
        runtime_root=str(runtime or Path(project) / "runtime"),
        pac_bundle=str(directory / "sampler.json"),
    )
    # Leave the source data, model, identity and validation panel read-only.
    bindings["ray_ports"] = {
        "head": 17379, "node_manager": 17401, "object_manager": 17402,
        "dashboard": 17403, "metrics": 17404, "worker_min": 17500, "worker_max": 17699,
    }
    return frozen, bindings, assets


def bind_sampler(manifest_path, output):
    import torch
    from torchdata.stateful_dataloader import StatefulDataLoader
    from torchdata.stateful_dataloader.sampler import RandomSampler

    proof = read_json(SPEC / "d-s-control.json")["sampling"]
    manifest_path = Path(manifest_path)
    manifest = read_json(manifest_path)
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != proof["manifest_file_sha256"]:
        raise ValueError("D-S training manifest differs from the audited sampling source")
    data = range(len(manifest["ids"]) * len(manifest["active_tasks"]))
    loader = StatefulDataLoader(
        data, batch_size=BATCH, num_workers=8, drop_last=False,
        sampler=RandomSampler(data, generator=torch.Generator().manual_seed(0)),
    )
    indices = [idx for batch in loader for idx in batch.tolist()]
    prefix = indices[:WARMUP * BATCH]
    membership = digest([sorted(prefix[i:i+BATCH]) for i in range(0, len(prefix), BATCH)])
    if (membership != proof["warm_batch_membership_sha256"]
            or digest(prefix) != proof["warm_order_sha256"]
            or digest(indices) != proof["permutation_sha256"]):
        raise ValueError("Native D-S consumption fingerprint changed")
    bundle = {
        "indices": indices, "ids_sha256": digest(manifest["ids"]),
        "seed": 0, "permutation_sha256": proof["permutation_sha256"],
        "training_manifest_sha256": digest(manifest),
    }
    write_json(output, bundle)
    return {"first_50_batches": "verified", "assignments": len(prefix), **proof}


def _verify_pac_runtime(bindings):
    root = Path(bindings["runtime_root"])
    receipt = read_json(root / "project_overlay.json")
    trainer = "verl/trainer/ppo/ray_trainer.py"
    if (receipt.get("dpac") != SETTINGS["version"]
            or receipt["patched_sha256"].get(trainer)
                != hashlib.sha256((root / trainer).read_bytes()).hexdigest()):
        raise ValueError("Build the isolated D-PAC runtime first")


def generate(directory, project, runtime, control_resolved=None):
    config, bindings, assets = settings(directory, project=project, runtime=runtime)
    _verify_pac_runtime(bindings)
    spec = compile_launch(config, bindings)
    resolved = resolve_launch(spec)
    if (resolved["trainer"]["total_training_steps"] != 276
            or resolved["data"]["dataloader_num_workers"] != 0
            or resolved["data"]["sampler"]["class_name"] != "PACSampler"):
        raise ValueError("D-PAC resolved config differs from v1.1")
    if control_resolved:
        _compare_control(resolved, read_json(control_resolved))
    for name, value in (("config", config), ("bindings", bindings), ("assets", assets),
                        ("resolved", resolved), ("launch", spec)):
        write_json(directory / (name + ".json"), value)
    proposal = {
        "schema": 1, "scope": "humanlm-research-stage", "approved": False,
        "stage_id": "rq4_dpac_v11", "total_cap_usd": 180, "deadline_unix": None,
        "pod_lease_excluded_from_cap": True, "storage_ceiling_usd": 3, "max_api_requests": 48000,
        "training_stop_ceiling_by_run": {RUN_ID: STOP},
        "training_rpm": 240, "evaluation_rpm": 240, "modal_volume_name": None,
        "ledger_path": ROOT + "/shared/rq4_dpac_v11_total_budget.json",
        "evaluation_compute_ceiling_by_target": {},
        "actions": {f"{kind}/{RUN_ID}": spec["authorization_identity"] for kind in ("preflight", "train")},
    }
    from humanlm_project.rq4.evaluate import evaluation_policy
    proposal.update(evaluation_policy(spec))
    write_json(directory / "stage.proposed.json", proposal)
    return spec


def _compare_control(current, control):
    import copy

    pac, ds = copy.deepcopy(current), copy.deepcopy(control)
    for cfg in (pac, ds):
        cfg["data"].pop("dataloader_num_workers", None)
        cfg["data"].pop("sampler", None)
        cfg["data"]["research"].pop("pac_bundle", None)
        # Dataset path is workspace-specific. Its exact class name and settings still match.
        cfg["data"]["custom_cls"].pop("path", None)
        for key in ("train_files", "val_files", "cache_dir"):
            cfg["data"].pop(key, None)
    for key in ("algorithm", "actor_rollout_ref", "critic", "reward_model", "data"):
        if pac[key] != ds[key]:
            raise ValueError("D-S resolved configuration differs in " + key)
    for key in ("total_training_steps", "total_epochs", "save_freq", "test_freq",
                "val_before_train", "nnodes", "n_gpus_per_node", "critic_warmup"):
        if pac["trainer"].get(key) != ds["trainer"].get(key):
            raise ValueError("D-S trainer setting differs in " + key)


def run(directory, auth_path, resume=None):
    from humanlm_project.research_execution import authorize, checkpoint_receipt, run_training
    from humanlm_project.research_preflight import preflight

    config, bindings, assets = (read_json(directory / (k + ".json")) for k in ("config", "bindings", "assets"))
    auth = read_json(auth_path)
    spec = compile_launch(config, bindings, resume=resume)
    authorize(auth, action="train/" + RUN_ID, identity=spec["authorization_identity"])
    if config["run_id"] != RUN_ID or config["resources"]["storage_root"] != ROOT:
        raise ValueError("Only the isolated D-PAC run is supported")
    _verify_pac_runtime(bindings)
    asset_path = directory / "preflight.json"
    tm = Path(bindings["train_file"]).with_name("manifest.json")
    sampler_path = Path(bindings["pac_bundle"])
    if not sampler_path.exists():
        bind_sampler(tm, sampler_path)
    bundle = read_json(sampler_path)
    proof = read_json(SPEC / "d-s-control.json")["sampling"]
    if (digest(bundle["indices"]) != proof["permutation_sha256"]
            or bundle["training_manifest_sha256"] != config["science"]["training_manifest_sha256"]
            or bundle["seed"] != config["science"]["seed"]):
        raise ValueError("Run-bound sampler assets differ from the audited training data")
    receipt = preflight(
        config, bindings, auth, model_receipt=read_json(assets["Q_model_receipt"]),
        identity_manifest=assets["identity_manifest"], training_manifest=tm,
        judge_probe_receipt=None, output=asset_path, checks_during_training=True,
    )
    full = None
    if resume:
        identity = read_json(Path(resume).parent / "research_run_identity.json")
        full = checkpoint_receipt(resume, world_size=identity["world_size"],
                                  science_sha256=identity["science_sha256"],
                                  runtime_sha256=identity["runtime_sha256"])
    return run_training(config, bindings, auth, receipt, resume=resume, resume_receipt=full)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--destination", required=True)
    build.add_argument("--verl", required=True)
    build.add_argument("--recipe", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--directory", type=Path, required=True)
    prepare.add_argument("--project")
    prepare.add_argument("--runtime")
    prepare.add_argument("--control-resolved", type=Path)
    bind = sub.add_parser("bind")
    bind.add_argument("--directory", type=Path, required=True)
    train = sub.add_parser("run")
    train.add_argument("--directory", type=Path, required=True)
    train.add_argument("--authorization", type=Path, required=True)
    train.add_argument("--resume")
    args = parser.parse_args(argv)
    if args.command == "build":
        from humanlm_project.rq4.runtime import build_runtime
        print(build_runtime(args.destination, verl_source=args.verl, recipe_checkout=args.recipe))
    elif args.command == "prepare":
        spec = generate(args.directory.resolve(), args.project, args.runtime, args.control_resolved)
        print(json.dumps({"run": RUN_ID, "evaluation_steps": EVAL_STEPS, "science_sha256": spec["science_sha256"]}))
    elif args.command == "bind":
        b = read_json(args.directory / "bindings.json")
        print(json.dumps(bind_sampler(Path(b["train_file"]).with_name("manifest.json"), b["pac_bundle"])))
    else:
        return run(args.directory, args.authorization, args.resume)


if __name__ == "__main__":
    main()
