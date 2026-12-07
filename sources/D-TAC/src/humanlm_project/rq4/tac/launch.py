"""Prepare TAC locally, or launch a separately authorized TAC run on a Pod."""
import argparse
import json
from pathlib import Path

from humanlm_project.io import read_json, write_json
from humanlm_project.research_runtime import compile_launch, resolve_launch
from humanlm_project.rq4.tac.config import (
    ARMS, BATCH, CONDITION, FAMILY, GROUP, HORIZON, ROOT, RUN_ID, SETTINGS, STOP, baseline,
)
from humanlm_project.rq4.tac.runtime import build_runtime, verify_runtime


def settings(project, runtime, stop, *, train_file=None, validation_file=None):
    frozen = baseline()
    config = {
        "schema": 1,
        "experiment_family": FAMILY,
        "condition": CONDITION,
        "run_id": RUN_ID,
        "science": {**frozen["science"], "tac": SETTINGS},
        "resources": {**frozen["resources"], "storage_root": ROOT},
        "execution": {"execute": False, "stop_step": stop},
    }
    bindings = {
        **frozen["bindings"],
        "project_root": str(project),
        "runtime_root": str(runtime),
        "ray_ports": {"head": 18379, "node_manager": 18401, "object_manager": 18402,
                      "dashboard": 18403, "metrics": 18404, "worker_min": 18500, "worker_max": 18699},
    }
    if train_file:
        bindings["train_file"] = train_file
    if validation_file:
        bindings["val_file"] = validation_file
    bindings["tac_manifest"] = str(Path(bindings["train_file"]).with_name("manifest.json"))
    return config, bindings, frozen["assets"]


def verify_resolved(resolved):
    data = resolved["data"]
    config = resolved["actor_rollout_ref"]
    actor, rollout = config["actor"], config["rollout"]
    trainer = resolved["trainer"]
    if (data["train_batch_size"] != BATCH or data["val_size"] != 500
            or data["dataloader_num_workers"] != 0 or data["sampler"]["class_name"] != "TACSampler"
            or data["research"]["active_tasks"] != list(ARMS)
            or rollout["n"] != GROUP or rollout["tensor_model_parallel_size"] != 1
            or rollout["temperature"] != 0.8 or data["max_prompt_length"] != 5120
            or data["max_response_length"] != 1024
            or resolved["algorithm"]["adv_estimator"] != "grpo"
            or not resolved["algorithm"]["norm_adv_by_std_in_grpo"]
            or actor["strategy"] != "fsdp" or actor["fsdp_config"]["use_orig_params"]
            or actor["ulysses_sequence_parallel_size"] != 1
            or actor["ppo_mini_batch_size"] * GROUP != 16 or actor["ppo_epochs"] != 1
            or trainer["use_legacy_worker_impl"] == "disable" or trainer["n_gpus_per_node"] != 8
            or trainer["total_training_steps"] != HORIZON):
        raise ValueError("TAC resolved config differs from the frozen J-orig state protocol")


def prepare(directory, project, runtime, stop=STOP, *, train_file=None, validation_file=None):
    verify_runtime(runtime)
    config, bindings, assets = settings(project, runtime, stop, train_file=train_file,
                                         validation_file=validation_file)
    spec = compile_launch(config, bindings)
    resolved = resolve_launch(spec)
    verify_resolved(resolved)
    for name, document in (("config", config), ("bindings", bindings), ("assets", assets),
                           ("launch", spec), ("resolved", resolved)):
        write_json(directory / (name + ".json"), document)
    return spec


def resume_proof(spec, resume):
    from humanlm_project.research_execution import checkpoint_receipt

    checkpoint = Path(resume)
    run = checkpoint.parent
    identity = read_json(run / "research_run_identity.json")
    if (run / "latest_checkpointed_iteration.txt").read_text().strip() != checkpoint.name.removeprefix("global_step_"):
        raise ValueError("Resume from the latest complete same-run TAC checkpoint")
    saved = run / "latest_recovery_receipt.json"
    if saved.is_file():
        proof = read_json(saved)
        if proof["step"] == int(checkpoint.name.removeprefix("global_step_")):
            return proof
    # A trainer interruption may happen after the native save marker, before
    # the launcher writes its exit receipt. Verify the marked full checkpoint.
    return checkpoint_receipt(checkpoint, world_size=identity["world_size"],
                              science_sha256=spec["science_sha256"], runtime_sha256=identity["runtime_sha256"])


def run(directory, authorization, resume=None):
    from humanlm_project.research_execution import authorize, pod_only, run_training
    from humanlm_project.research_preflight import preflight

    config, bindings, assets = (read_json(directory / (name + ".json"))
                                for name in ("config", "bindings", "assets"))
    pod_only(bindings["project_root"])
    verify_runtime(bindings["runtime_root"])
    spec = compile_launch(config, bindings, resume=resume)
    verify_resolved(resolve_launch(spec))
    auth = read_json(authorization)
    authorize(auth, action=f"train/{RUN_ID}", identity=spec["authorization_identity"])
    proof = resume_proof(spec, resume) if resume else None
    receipt = preflight(
        config, bindings, auth, model_receipt=read_json(assets["Q_model_receipt"]),
        identity_manifest=assets["identity_manifest"], training_manifest=bindings["tac_manifest"],
        judge_probe_receipt=None, output=directory / "preflight.json", checks_during_training=True,
    )
    return run_training(config, bindings, auth, receipt, resume=resume, resume_receipt=proof)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="copy and patch the pinned source locally")
    build.add_argument("--destination", required=True)
    build.add_argument("--verl", required=True)
    build.add_argument("--recipe", required=True)
    prep = commands.add_parser("prepare", help="resolve Hydra on CPU without starting training")
    prep.add_argument("--directory", type=Path, required=True)
    prep.add_argument("--project", type=Path, required=True)
    prep.add_argument("--runtime", type=Path, required=True)
    prep.add_argument("--stop-step", type=int, default=STOP)
    prep.add_argument("--train-file")
    prep.add_argument("--validation-file")
    train = commands.add_parser("run", help="run only on a Pod with separate paid authorization")
    train.add_argument("--directory", type=Path, required=True)
    train.add_argument("--authorization", type=Path, required=True)
    train.add_argument("--resume")
    args = parser.parse_args(argv)
    if args.command == "build":
        print(build_runtime(args.destination, verl_source=Path(args.verl).resolve(),
                            recipe_checkout=Path(args.recipe).resolve()))
    elif args.command == "prepare":
        spec = prepare(args.directory, args.project.resolve(), args.runtime.resolve(), args.stop_step,
                       train_file=args.train_file, validation_file=args.validation_file)
        print(json.dumps({"run": RUN_ID, "science_sha256": spec["science_sha256"],
                          "authorization_identity": spec["authorization_identity"]}))
    else:
        run(args.directory, args.authorization, args.resume)
