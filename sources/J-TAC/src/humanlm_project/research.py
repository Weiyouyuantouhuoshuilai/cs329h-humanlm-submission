"""Free planning entrypoint. Deliberately contains no cloud execution commands."""
import argparse
import copy
import json
import re
from .io import digest
from .protocol import STATE_CONFIG
from .conditioning_prompt import identity as conditioning_identity
from .judge_profile import frozen_judges, profile_identity

Q = {"repository": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218"}
H = {"repository": "snap-stanford/humanlm-opinion", "revision": "4065187f3747cd1730d8fdd6a0b065b687cf3d72"}
TASKS = tuple(STATE_CONFIG)
STATES = TASKS[:-1]
CONDITIONS = {
    "J-fix": (Q, TASKS, False, 276),
    "Com-native": (Q, ("communication",), False, 60),
    "Com-penalty": (Q, ("communication",), False, 60),
    "C": (H, ("response",), True, 50),
    "N": (H, ("response",), False, 50),
    "U": (H, STATES, False, 50),
    "E1": (H, ("stance", "value", "goal"), False, 25),
    "E2": (H, ("emotion", "belief", "communication"), False, 25),
}

def preset(condition, run_id):
    init, tasks, conditioning, horizon = CONDITIONS[condition]
    from .training_baseline import WEEKEND, LEGACY
    profile=LEGACY if condition.startswith("Com-") else WEEKEND
    return copy.deepcopy({
        "schema": 1, "run_id": run_id, "condition": condition,
        "science": {"initial_model": init, "reference_model": init,
            **({"conditioning_prompt": conditioning_identity()} if conditioning else {}),
            "recipe_revision": "6a7dbd3f143fc0a9af599ed7a458fc503341f846",
            "verl_revision": "32705dc135c9a4a06f359361b3d394610ad07e0c",
            "active_tasks": list(tasks), "conditioning": conditioning,
            "batch_size": 32, "group_size": 4, "global_mini_trajectories": 16,
            "horizon": horizon, "seed": 0, "learning_rate": 1e-6, "warmup_steps": 0,
            "scheduler": "constant", "runtime_profile": profile,
            "engine_max_tokens": 1024 if profile==LEGACY else None,
            "identity_fix": condition == "J-fix" or condition.startswith("Com-"),
            "penalty": None, "judge_protocol": frozen_judges()["protocol_id"],
            "judges_sha256": profile_identity(), "identity_manifest_sha256": None,
            "training_manifest_sha256": None, "state_cache_sha256": None},
        "resources": {"gpu_ids": [0, 1, 2, 3], "tensor_parallel": 1,
            "sequence_parallel": 1, "evaluation_backend": "modal",
            "storage_root": "/workspace/humanlm-cache/research"},
        "execution": {"execute": False, "stop_step": min(5, horizon)},
    })

def validate(config):
    if config.get("experiment_family") == "rq4-jtac":
        from .rq4.jtac.config import validate as validate_jtac
        return validate_jtac(config)
    if config.get("experiment_family") == "rq4-tac":
        from .rq4.tac.config import validate as validate_tac
        return validate_tac(config)
    if config.get("experiment_family") == "rq2-D":
        from .rq2_d import validate as validate_d
        return validate_d(config)
    if config.get("schema") != 1 or config.get("condition") not in CONDITIONS:
        raise ValueError("Unknown schema/condition")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}", config.get("run_id", "")):
        raise ValueError("Unsafe run ID")
    s, r, e = (config[k] for k in ("science", "resources", "execution"))
    init, tasks, conditioned, horizon = CONDITIONS[config["condition"]]
    if config["condition"] in ("C","N") and s.get("horizon") in (100,150): horizon=s["horizon"]  # User-approved optional extension; stage still stops at50 initially
    if s["initial_model"] != init or s["reference_model"] != init:
        raise ValueError("Initial/reference revision mismatch")
    if s["active_tasks"] != list(tasks) or s["conditioning"] is not conditioned:
        raise ValueError("Task routing/conditioning mismatch")
    if TASKS[-1] != "response" or len(TASKS) != 7:
        raise ValueError("Full native reward schema/order changed")
    from .training_baseline import runtime_profile
    runtime_profile(s)
    for key, value in {"batch_size":32,"group_size":4,"global_mini_trajectories":16,
                       "horizon":horizon,"seed":0,
                       "learning_rate":1e-6,"warmup_steps":0,"scheduler":"constant",
                       "recipe_revision":"6a7dbd3f143fc0a9af599ed7a458fc503341f846",
                       "verl_revision":"32705dc135c9a4a06f359361b3d394610ad07e0c"}.items():
        if s.get(key) != value: raise ValueError(f"Science contract changed: {key}")
    if s.get("judge_protocol") != frozen_judges()["protocol_id"] or s.get("judges_sha256") != profile_identity():
        raise ValueError("Frozen research Judge changed; use a new version/run")
    if conditioned:
        from .conditioning_prompt import identity
        if s.get("conditioning_prompt")!=identity():raise ValueError("Conditioning prompt version changed")
    ids = r["gpu_ids"]
    if not ids or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("GPU IDs must be unique nonnegative integers")
    if r["tensor_parallel"] != 1 or r["sequence_parallel"] != 1:
        raise ValueError("Only current audited DP profile supported; other topology needs validation")
    if 128 % len(ids) or 16 % len(ids):
        raise ValueError("DP partition must divide rollout128 and global mini16")
    if r["evaluation_backend"] != "modal" or not r["storage_root"].startswith("/workspace/"):
        raise ValueError("Evaluation/storage contract changed")
    if e.get("execute") is not False:
        raise ValueError("This local entrypoint cannot authorize paid execution")
    if type(e["stop_step"]) is not int or not 0 < e["stop_step"] <= horizon:
        raise ValueError("Execution stop outside formal horizon")
    if config["condition"] != "Com-penalty" and s["penalty"] is not None:
        raise ValueError("Reward change requires separately named condition")
    if s["penalty"] is not None:
        from .research_penalty import validate_penalty
        validate_penalty(s["penalty"])
    missing = [k for k in ("identity_manifest_sha256", "training_manifest_sha256") if not s[k]]
    if conditioned and not s["state_cache_sha256"]: missing.append("state_cache_sha256")
    if config["condition"] == "Com-penalty" and s["penalty"] is None: missing.append("penalty_selection")
    return {"valid_plan":True,"execution_ready":False,"missing_assets":missing,
        "science_sha256":digest(s),"resources_sha256":digest(r),
        "rollouts_per_step":128,"optimizer_updates_per_step":8,
        "gpu_profile_status":"arithmetic_only_not_gpu_validated",
        "training_prompt_exposures":32*e["stop_step"],
        "explicit_group_tasks":list(tasks),"full_reward_schema":list(TASKS)}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["plan","validate","offline-replay","build-runtime","compile-launch","resolve-launch"])
    parser.add_argument("--config")
    parser.add_argument("--input", help="Existing prepared four-candidate groups JSONL; streamed, never downloaded")
    parser.add_argument("--bindings")
    parser.add_argument("--destination")
    parser.add_argument("--verl-source")
    parser.add_argument("--recipe-checkout")
    args=parser.parse_args()
    if args.command == "build-runtime":
        if not all((args.destination,args.verl_source,args.recipe_checkout)):parser.error("Explicit destination and both source checkouts required")
        from .research_runtime import build
        result={"runtime":str(build(args.destination,verl_source=args.verl_source,recipe_checkout=args.recipe_checkout)),"gpu_validation":"pending"}
    elif args.command in ("compile-launch","resolve-launch"):
        if not args.config or not args.bindings:parser.error("Explicit --config and --bindings required")
        from .research_runtime import compile_launch,resolve_launch
        with open(args.config) as f:cfg=json.load(f)
        with open(args.bindings) as f:bindings=json.load(f)
        result=compile_launch(cfg,bindings)
        if args.command=="resolve-launch":result={"resolved":resolve_launch(result),"execution_ready":False}
    elif args.command == "offline-replay":
        if not args.input or args.config: parser.error("offline-replay requires --input only")
        from .research_penalty import replay_file
        result=replay_file(args.input)
    else:
        if not args.config or args.input: parser.error("plan/validate requires --config only")
        with open(args.config) as f: cfg=json.load(f)
        result=validate(cfg)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__ == "__main__": main()
