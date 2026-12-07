"""Local RQ3 preparation CLI; deliberately offers no paid execution command."""
import argparse
import json
from pathlib import Path
from ..io import read_json, write_json
from .config import make_config, validate, exposure_requirements, GROUPS, DIRECT_STEPS
from .jobs import training_plan, evaluation_plan, dispatch_free


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command")
    sub.add_parser("plan")
    init = sub.add_parser("init")
    init.add_argument("--kind", choices=[*GROUPS, "E-R"], required=True)
    init.add_argument("--run-id", required=True)
    init.add_argument("--gpu-ids", default="0,1,2,3,4,5,6,7")
    init.add_argument("--horizon", type=int)
    init.add_argument("--stop-step", type=int)
    init.add_argument("--initial-model", help="Small JSON model identity or export receipt; never a weights file")
    init.add_argument("--output")
    v = sub.add_parser("validate"); v.add_argument("--config", required=True)
    v.add_argument("--eligible-rows", type=int)
    launch = sub.add_parser("compile-launch"); launch.add_argument("--config", required=True)
    launch.add_argument("--bindings", required=True); launch.add_argument("--resume")
    launch.add_argument("--resolve", action="store_true"); launch.add_argument("--output")
    train = sub.add_parser("train-plan"); train.add_argument("--config", required=True)
    train.add_argument("--bindings", required=True); train.add_argument("--assets", required=True)
    train.add_argument("--resume-step", type=int, default=0); train.add_argument("--output")
    evaluate = sub.add_parser("eval-plan"); evaluate.add_argument("--job", required=True)
    evaluate.add_argument("--output")
    for command in ("partial", "merge", "panel", "analyze"):
        command_p = sub.add_parser(command); command_p.add_argument("--job", required=True)
        command_p.add_argument('--authorization',help='Only needed for separately frozen test preparation')
    args = p.parse_args(argv)
    if args.command in (None, "plan"):
        result = {"design": "RQ3 core200 v3", "training": {"E1": list(GROUPS["E1"]), "E2": list(GROUPS["E2"]),
                  "formal_horizon": 276, "initial_stop": 200, "E-R_initial_stop": 100,
                  "responder": "Q proposed; deferred, no ablations scheduled"},
                  "direct_evaluation_steps": list(DIRECT_STEPS),
                  "default_anchor": "Independent Q0 experts; reuse compatible J-orig0 only",
                  "no_required_U": True, "paid_execution_approved": False}
    elif args.command == "init":
        model = read_json(args.initial_model) if args.initial_model else None
        if model and "model" in model:
            model = model["model"]
        result = make_config(args.kind, args.run_id, gpu_ids=[int(n) for n in args.gpu_ids.split(',')],
                             initial_model=model, horizon=args.horizon, stop_step=args.stop_step)
    elif args.command == "validate":
        config = read_json(args.config); result = validate(config)
        if args.eligible_rows is not None:
            result["training_pool"] = exposure_requirements(config, args.eligible_rows)
    elif args.command == "compile-launch":
        from ..research_runtime import compile_launch, resolve_launch
        result = compile_launch(read_json(args.config), read_json(args.bindings), resume=args.resume)
        if args.resolve:
            result = {"resolved": resolve_launch(result), "paid_execution_approved": False}
    elif args.command == "train-plan":
        assets=read_json(args.assets)
        for split in ('train','validation'):
            if assets.get(split+'_cache_metadata') and not assets.get(split+'_expected_cache'):
                assets[split+'_expected_cache']=read_json(assets[split+'_cache_metadata'])['expected_cache']
        result = training_plan(read_json(args.config), read_json(args.bindings), assets, resume_step=args.resume_step)
    elif args.command == "eval-plan":
        job=read_json(args.job)
        if job.get('cache_metadata'):
            job['expected_cache']=read_json(job.pop('cache_metadata'))['expected_cache']
        result = evaluation_plan(**job)
    else:
        result = dispatch_free("rq3-" + args.command, read_json(args.job),
                               read_json(args.authorization) if args.authorization else None)
    if getattr(args, "output", None):
        if Path(args.output).exists():
            raise FileExistsError("Choose a new metadata output file")
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
