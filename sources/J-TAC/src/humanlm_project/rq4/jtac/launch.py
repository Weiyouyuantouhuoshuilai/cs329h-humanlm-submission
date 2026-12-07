"""Build and verify J-TAC offline, with explicit entry points for later Pod use."""
import argparse
import json
from pathlib import Path
import subprocess

from humanlm_project.io import read_json, write_json
from humanlm_project.research_runtime import compile_launch, resolve_launch
from humanlm_project.rq4.jtac.config import CONDITION, FAMILY, ROOT, RUN_ID, STOP, baseline
from humanlm_project.rq4.jtac.evaluation import export_endpoint, plan, prepare_endpoint
from humanlm_project.rq4.tac.launch import resume_proof
from humanlm_project.rq4.tac.runtime import TRAINER, file_hash, replace_hook
from humanlm_project.rq4.tac.runtime import build_runtime as build_tac_runtime
from humanlm_project.rq4.tac.runtime import verify_runtime as verify_tac_runtime


def build_runtime(destination, *, verl_source, recipe_checkout):
    """Build the D-TAC runtime and add checkpoint protection for J-TAC."""
    root = build_tac_runtime(destination, verl_source=verl_source, recipe_checkout=recipe_checkout)
    trainer = root / TRAINER
    anchor = "                                    self._save_checkpoint()\n"
    source = replace_hook(
        trainer.read_text(), anchor, anchor +
        "                                    if tac_active:\n"
        "                                        from humanlm_project.rq4.jtac.evaluation import pin_committed_checkpoint\n"
        "                                        pin_committed_checkpoint(self.config.trainer.default_local_dir,\n"
        "                                                                 self.config.trainer.n_gpus_per_node, self.global_steps)\n",
    )
    compile(source, str(trainer), "exec")
    trainer.write_text(source)
    receipt_path = root / "project_overlay.json"
    receipt = read_json(receipt_path)
    receipt["jtac"] = True
    receipt["patched_sha256"][TRAINER] = file_hash(trainer)
    write_json(receipt_path, receipt)
    return root


def verify_runtime(runtime):
    verify_tac_runtime(runtime)
    if read_json(Path(runtime) / "project_overlay.json").get("jtac") is not True:
        raise ValueError("Build the isolated J-TAC runtime first")


def settings(project, runtime, stop):
    frozen = baseline()
    config = {
        "schema": 1, "experiment_family": FAMILY, "condition": CONDITION, "run_id": RUN_ID,
        "science": {**frozen["science"], "tac": frozen["tac"]},
        "resources": {**frozen["resources"], "storage_root": ROOT},
        "execution": {"execute": False, "stop_step": stop},
    }
    bindings = {
        **frozen["bindings"], "project_root": str(project), "runtime_root": str(runtime),
        "ray_ports": {"head": 19379, "node_manager": 19401, "object_manager": 19402,
                      "dashboard": 19403, "metrics": 19404, "worker_min": 19500, "worker_max": 19699},
    }
    bindings["tac_manifest"] = str(Path(bindings["train_file"]).with_name("manifest.json"))
    return config, bindings, frozen["assets"]


def verify_resolved(resolved, bindings):
    """Compare the resolved settings with J-orig and check the joint sampler overrides."""
    frozen = baseline()
    # Resolve J-orig using the same installed J-orig defaults. All actor/reward
    # and native dataset options must compare equal except for TAC scheduling.
    reference = {
        "schema": 1, "condition": "J-fix", "run_id": "j-original8-weekend-20261204-v1",
        "science": frozen["science"], "resources": frozen["resources"],
        "execution": {"execute": False, "stop_step": STOP},
    }
    original = resolve_launch(compile_launch(reference, bindings))
    for key in ("algorithm", "actor_rollout_ref", "critic", "reward_model"):
        if resolved[key] != original[key]:
            raise ValueError(f"J-TAC changed the native J-orig {key} configuration")
    data = resolved["data"]
    ignored = {"cache_dir", "dataloader_num_workers", "sampler", "research"}
    if ({k: v for k, v in data.items() if k not in ignored}
            != {k: v for k, v in original["data"].items() if k not in ignored}
            or data["dataloader_num_workers"] != 0
            or data["sampler"]["class_name"] != "JointTACSampler"
            or data["research"] != {"tac_manifest": bindings["tac_manifest"]}):
        raise ValueError("J-TAC changed the native J-orig dataset or sampler setup")
    ignored_trainer = {"default_local_dir", "experiment_name", "resume_mode", "resume_from_path"}
    if ({k: v for k, v in resolved["trainer"].items() if k not in ignored_trainer}
            != {k: v for k, v in original["trainer"].items() if k not in ignored_trainer}):
        raise ValueError("J-TAC changed a native J-orig trainer setting")


def prepare(directory, project, runtime, recipe, stop=STOP):
    """Write the resolved training configuration and the fixed-panel evaluation plan."""
    verify_runtime(runtime)
    config, bindings, assets = settings(project, runtime, stop)
    revision = subprocess.check_output(["git", "-C", str(recipe), "rev-parse", "HEAD"], text=True).strip()
    if revision != config["science"]["recipe_revision"] or not (recipe / "reward_function.py").is_file():
        raise ValueError("Evaluation must use the pinned J-orig native HumanLM recipe directory")
    spec = compile_launch(config, bindings)
    resolved = resolve_launch(spec)
    verify_resolved(resolved, bindings)
    evaluation = plan(config, recipe)
    for name, document in (
        ("config", config), ("bindings", bindings), ("assets", assets), ("launch", spec),
        ("resolved", resolved), ("evaluation", evaluation),
    ):
        write_json(directory / (name + ".json"), document)
    return spec


def run(directory, authorization, resume):
    from humanlm_project.research_execution import authorize, pod_only, run_training
    from humanlm_project.research_preflight import preflight

    config, bindings, assets = (read_json(directory / (name + ".json"))
                                for name in ("config", "bindings", "assets"))
    pod_only(bindings["project_root"])
    verify_runtime(bindings["runtime_root"])
    spec = compile_launch(config, bindings, resume=resume)
    auth = read_json(authorization)
    authorize(auth, action=f"train/{RUN_ID}", identity=spec["authorization_identity"])
    verify_resolved(resolve_launch(spec), bindings)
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
    build = commands.add_parser("build", help="build an isolated runtime from pinned source")
    build.add_argument("--destination", type=Path, required=True)
    build.add_argument("--verl", type=Path, required=True)
    build.add_argument("--recipe", type=Path, required=True)
    prep = commands.add_parser("prepare", help="resolve configuration and write the evaluation plan offline")
    prep.add_argument("--directory", type=Path, required=True)
    prep.add_argument("--project", type=Path, required=True)
    prep.add_argument("--runtime", type=Path, required=True)
    prep.add_argument("--evaluation-recipe", type=Path, required=True)
    prep.add_argument("--stop-step", type=int, default=STOP)
    train = commands.add_parser("run", help="run on Pod after separate cost authorization")
    train.add_argument("--directory", type=Path, required=True)
    train.add_argument("--authorization", type=Path, required=True)
    train.add_argument("--resume")
    export = commands.add_parser("export", help="export a protected endpoint after authorization")
    export.add_argument("--directory", type=Path, required=True)
    export.add_argument("--step", type=int, required=True)
    export.add_argument("--authorization", type=Path, required=True)
    endpoint = commands.add_parser("prepare-endpoint", help="prepare an existing export for fixed-panel evaluation")
    endpoint.add_argument("--directory", type=Path, required=True)
    endpoint.add_argument("--step", type=int, required=True)
    endpoint.add_argument("--deadline-unix", type=float)
    args = parser.parse_args(argv)
    if args.command == "build":
        print(build_runtime(args.destination.resolve(), verl_source=args.verl.resolve(),
                            recipe_checkout=args.recipe.resolve()))
        return
    if args.command == "prepare":
        spec = prepare(args.directory, args.project.resolve(), args.runtime.resolve(),
                       args.evaluation_recipe.resolve(), args.stop_step)
        result = {"run": RUN_ID, "science_sha256": spec["science_sha256"],
                  "authorization_identity": spec["authorization_identity"]}
    elif args.command == "run":
        result = run(args.directory, args.authorization, args.resume)
    elif args.command == "export":
        result = export_endpoint(args.directory, args.step, args.authorization)
    else:
        result = prepare_endpoint(args.directory, args.step, deadline_unix=args.deadline_unix)
    print(json.dumps(result, indent=2))
