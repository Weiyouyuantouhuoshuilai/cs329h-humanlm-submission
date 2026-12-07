"""Run the existing pinned recipe on a persistent single RunPod lease."""
import ast, contextlib, fcntl, hashlib, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
from .io import read_json, write_json, digest
from .training_runtime import command, require_authorization
ROOT = Path(__file__).resolve().parents[2]
CONFIG = "configs/runpod/opinion_joint.json"
PLATFORM = "configs/runpod/platform.json"
EXECUTION = "configs/runpod/execution.json"

class LocalVolume:
    """Filesystem adapter for existing generation/export helpers; no Modal calls."""
    def __init__(self, root="/workspace/humanlm-cache"): self.root = Path(root)
    def read_file(self, name): yield (self.root / name.lstrip("/")).read_bytes()
    def commit(self): pass
    def reload(self): pass
    def batch_upload(self): return contextlib.nullcontext(self)
    def put_file(self, source, name):
        dest = self.root / name.lstrip("/"); dest.parent.mkdir(parents=True, exist_ok=True)
        if Path(source).resolve() != dest.resolve(): shutil.copy2(source, dest)

def settings(): return read_json(ROOT / CONFIG), read_json(ROOT / PLATFORM), read_json(ROOT / EXECUTION)

def source_identity():
    cfg, _, _ = settings(); runtime = ROOT / cfg["runtime_overlay"]
    files = list((ROOT / "src/humanlm_project").rglob("*.py"))
    files += list((ROOT / "src/humanlm_project/assets").rglob("*"))
    files += list((runtime / "recipe/humanlm").rglob("*"))
    files += [p for p in runtime.rglob("*") if p.suffix in (".py", ".yaml", ".yml", ".json", ".jinja", ".sh") and "__pycache__" not in p.parts]
    files += list((ROOT / "configs/runpod").glob("*.json"))
    files += [ROOT / "configs/training_judges.json", ROOT / "data/training" / cfg["dataset_candidate"] / "train.parquet", ROOT / "data/training" / cfg["dataset_candidate"] / cfg["validation_filename"]]
    # Cluster paths are reconstructed, not scientific source. Auth/primary selection are operational.
    ignored = {"cluster_config.sh", "authorization.json", "test.authorization.json", "platform.json"}
    def file_sha(p):
        with p.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()
    hashes = {str(p.relative_to(ROOT)): file_sha(p) for p in sorted(set(files)) if p.is_file() and p.name not in ignored and "__pycache__" not in p.parts}
    return {"sha256": digest(hashes), "files": hashes, "config_sha256": digest(cfg)}

def compose_config(cfg, execution, resume=None):
    """Execute the exact shell launcher with a Python shim, without importing torch."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    runtime = ROOT / cfg["runtime_overlay"]
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary); capture = folder / "args.json"
        shim = folder / "python3"
        shim.write_text("#!" + sys.executable + "\nimport json,os,sys,subprocess\nfrom pathlib import Path\nif sys.argv[1:3]==['-m','verl.trainer.main_ppo']: Path(os.environ['HUMANLM_ARGS_CAPTURE']).write_text(json.dumps(sys.argv[3:]))\nelse: raise SystemExit(subprocess.call([sys.executable,*sys.argv[1:]]))\n")
        shim.chmod(0o700)
        cluster = folder / "cluster.sh"
        cluster.write_text("export ENV_FILE=/dev/null\nexport DATASET_DIR=/workspace/humanlm-cache/data\nexport MODEL_PATH=" + cfg["initial_model_local"] + "\nexport CACHE_DIR=/workspace/humanlm-cache/verl_cache\nexport OUTPUT_DIR=/workspace/humanlm-cache/runs/" + cfg["run_id"] + "\n")
        env = {**os.environ, "PATH": str(folder)+":"+os.environ["PATH"], "HUMANLM_ARGS_CAPTURE": str(capture), "CLUSTER_CONFIG": str(cluster)}
        subprocess.run(command(cfg, remote_root="/workspace/humanlm-cache", resume=resume, execution=execution), cwd=runtime, env=env, stdout=subprocess.DEVNULL, check=True)
        overrides = read_json(capture)
    with initialize_config_dir(config_dir=str(runtime / "verl/trainer/config"), version_base=None):
        resolved = OmegaConf.to_container(compose(config_name="ppo_trainer", overrides=overrides), resolve=True)
    expected = {"algorithm": resolved["algorithm"]["adv_estimator"], "batch": resolved["data"]["train_batch_size"], "group": resolved["actor_rollout_ref"]["rollout"]["n"], "horizon": resolved["trainer"]["total_training_steps"], "gpus": resolved["trainer"]["n_gpus_per_node"]}
    if expected != dict(algorithm="grpo", batch=32, group=4, horizon=276, gpus=8): raise RuntimeError("Scientific recipe changed")
    if resolved["trainer"]["resume_mode"] != ("resume_path" if resume else "disable"): raise RuntimeError("Unexpected auto-resume")
    return resolved

def environment():
    from .credentials import project_environment
    cfg, _, _ = settings()
    env = project_environment(ROOT, required=("OPENROUTER_API_KEY", "WANDB_API_KEY"))
    if env.get("WANDB_ENTITY") != cfg["wandb"]["entity"]: raise RuntimeError("W&B entity differs from frozen configuration")
    env.update(PYTHONPATH=":".join(map(str, [ROOT/"src", ROOT/cfg["runtime_overlay"], ROOT/cfg["runtime_overlay"]/"recipe", ROOT/"evaluation"])),
        HF_HOME="/workspace/humanlm-cache/huggingface", VLLM_CACHE_ROOT="/workspace/humanlm-cache/vllm", TORCHINDUCTOR_CACHE_DIR="/workspace/humanlm-cache/torchinductor", HUMANLM_COMPUTE_BACKEND="runpod", HUMANLM_CACHE_ROOT="/workspace/humanlm-cache")
    env.pop("HUMANLM_MODAL_VOLUME", None)
    return env

def install_paths():
    cfg, profile, _ = settings()
    physical = Path(profile["physical_cache"]); physical.mkdir(parents=True, exist_ok=True)
    links = {Path("/workspace/humanlm-cache"): physical, Path("/workspace/verl"): ROOT/cfg["runtime_overlay"], Path("/workspace/src"): ROOT/"src", Path("/workspace/data"): ROOT/"data/training", Path("/workspace/training_judges.json"): ROOT/"configs/training_judges.json"}
    for link, target in links.items():
        if link.exists() or link.is_symlink():
            if link.resolve() != target.resolve(): raise RuntimeError("Existing path conflicts: " + str(link))
        else: link.symlink_to(target, target_is_directory=target.is_dir())
    data = Path("/workspace/humanlm-cache/data") / cfg["dataset_candidate"]; data.mkdir(parents=True, exist_ok=True)
    for name in ["train.parquet", cfg["validation_filename"], "manifest.json"]:
        source = ROOT/"data/training"/cfg["dataset_candidate"]/name; target = data/name
        if target.exists() and hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(source.read_bytes()).digest(): raise RuntimeError("Dataset cache collision")
        if not target.exists(): shutil.copy2(source, target)

def preflight(cpu_only=False):
    cfg, profile, execution = settings()
    resolved = compose_config(cfg, execution)
    proof = {"config_sha256": digest(cfg), "source_identity": source_identity(), "resolved": resolved, "cpu_only": cpu_only, "gpu_verified": False}
    if not cpu_only:
        import torch, vllm, ray
        from verl.workers.fsdp_workers import ActorRolloutRefWorker
        from recipe.humanlm.reward_function import HumanLMRewardManager
        if torch.cuda.device_count() != 8: raise RuntimeError("Eight visible GPUs required")
        names = [torch.cuda.get_device_name(i) for i in range(8)]
        memories = [torch.cuda.get_device_properties(i).total_memory / 2**20 for i in range(8)]
        if any("A100" not in n or "SXM" not in n for n in names) or min(memories) < profile["min_vram_mib"]: raise RuntimeError("Expected8xA100SXM80")
        bootstrap = read_json(ROOT/"artifacts/runpod-migration/installed_environment.json")
        if torch.__version__ != bootstrap["torch"] or vllm.__version__ != bootstrap["vllm"]: raise RuntimeError("GPU software changed since bootstrap")
        topology = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True)
        # A user-selectedSXM node should expose NVLink paths; NCCL smoke verifies actual collectives.
        if "NV" not in topology: raise RuntimeError("No NVLink paths found; inspect topology before training")
        subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=8", str(ROOT/"infra/runpod/nccl_probe.py")], check=True, timeout=180)
        if shutil.disk_usage("/workspace/humanlm-cache").free / 2**30 < profile["minimum_disk_free_gib"]: raise RuntimeError("Insufficient free checkpoint storage")
        proof.update(gpu_verified=True, gpu_names=names, memory_mib=memories, topology=topology, torch=torch.__version__, vllm=vllm.__version__)
    write_json(ROOT/"artifacts/runpod-migration/preflight.json", proof)
    return {"cpu_config": "passed", "gpu_verified": proof["gpu_verified"], "config_sha256": digest(cfg)}

def clock_remaining(cfg):
    from datetime import datetime, timezone
    clock = read_json(ROOT/cfg["preflight_dir"]/"execution_clock.json")
    seconds = datetime.fromisoformat(clock["first_authorized_execution_utc"]).timestamp()+86400-time.time()
    if seconds <= 0: raise RuntimeError("Shared24h elapsed cap reached; no automatic clock reset")
    return seconds

def train(stop_step=276, resume_step=None):
    cfg, profile, execution = settings(); require_authorization(cfg, ROOT/cfg["authorization_file"])
    if profile.get("primary_selected") is not True: raise RuntimeError("Select only one full-training primary and reconcile shared budget first")
    if not 1 <= stop_step <= 276 or resume_step is not None and not 0 < resume_step < stop_step: raise ValueError("Invalid training interval")
    proof = read_json(ROOT/"artifacts/runpod-migration/preflight.json")
    if not proof.get("gpu_verified") or proof["source_identity"] != source_identity(): raise RuntimeError("Matching GPU preflight required")
    install_paths(); out = Path("/workspace/humanlm-cache/runs")/cfg["run_id"]; out.mkdir(parents=True, exist_ok=True)
    # Kernel-owned lock prevents concurrent launch; a stale PID file is never trusted.
    with (out/"trainer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity = out/"config.json"
        if identity.exists() and read_json(identity) != cfg: raise RuntimeError("Run identity collision")
        if resume_step is None and (identity.exists() or any(out.glob("global_step_*"))): raise RuntimeError("Existing run requires explicit resume")
        resume = str(out/f"global_step_{resume_step}") if resume_step else None
        if resume:
            from .runpod_recovery import check_checkpoint
            check_checkpoint(out, resume_step, cfg)
            if read_json(out/"runpod_identity.json")["source_sha256"] != source_identity()["sha256"]: raise RuntimeError("Resume source mismatch")
        receipt=out/"restore_receipt.json"
        if receipt.exists() and read_json(receipt).get("cost_reconciliation_required") is not False:raise RuntimeError("Reconcile outstanding API/lease costs after restore before continuing")
        from huggingface_hub import snapshot_download
        env = environment(); os.environ.update(env)
        started = time.monotonic(); duration = min(execution["timeout_seconds"], clock_remaining(cfg))
        if duration < 600: raise RuntimeError("Insufficient remaining time for initialization and safe checkpoint")
        snapshot_download(cfg["initial_model"], revision=cfg["initial_revision"], local_dir=cfg["initial_model_local"])
        if resume_step is None:
            seed=ROOT/"artifacts/runpod-migration/training_api_seed"
            for item in seed.iterdir():shutil.copy2(item,out/item.name)
        resolved = compose_config(cfg, execution, resume)
        write_json(identity, cfg); write_json(out/"resolved_continuation.json", resolved)
        write_json(out/"runpod_identity.json", {"config_sha256": digest(cfg), "source_sha256": source_identity()["sha256"], "world_size": 8, "image": profile["base_image"]})
        attempt_file=out/"runpod_attempts.json"; attempts=read_json(attempt_file) if attempt_file.exists() else {"attempts":[]}
        attempts["attempts"].append({"started_unix":time.time(),"resume_step":resume_step,"stop_step":stop_step})
        write_json(attempt_file,attempts)
        stop_request=out/"STOP_AFTER_STEP"; stop_request.unlink(missing_ok=True)
        cluster = out/"cluster_config.sh"
        cluster.write_text("export ENV_FILE=/dev/null\nexport DATASET_DIR=/workspace/humanlm-cache/data\nexport MODEL_PATH="+cfg["initial_model_local"]+"\nexport CACHE_DIR=/workspace/humanlm-cache/verl_cache\nexport OUTPUT_DIR="+str(out)+"\n")
        env.update(CLUSTER_CONFIG=str(cluster), HUMANLM_RUN_DIR=str(out), HUMANLM_RUN_ID=cfg["run_id"], HUMANLM_API_CAP=str(cfg["api_cap_usd"]), HUMANLM_API_MAX_REQUESTS=str(cfg["api_request_cap"]), HUMANLM_JUDGES_CONFIG=str(ROOT/"configs/training_judges.json"), HUMANLM_EXECUTION_STOP=str(stop_step), HUMANLM_EXECUTION_ATTEMPT=str(len(attempts["attempts"])), HUMANLM_RESUME_FROM=resume or "", HUMANLM_EXECUTION_DEADLINE=str(started+duration-20), HUMANLM_STEP_ESTIMATE_SECONDS="90", HUMANLM_SAVE_RESERVE_SECONDS="220", HUMANLM_VALIDATION_RESERVE_SECONDS="0", WANDB_MODE="online", WANDB_PROJECT=cfg["wandb"]["project"], WANDB_RUN_ID=cfg["run_id"], WANDB_RESUME="allow", WANDB_DIR=str(out), WANDB_DISABLE_CODE="true", WANDB_LOG_MODEL="false", WANDB_WATCH="false", WANDB_INIT_TIMEOUT="20")
        write_json(out/"trainer_pid.json", {"pid":os.getpid(),"started_unix":time.time()})
        try:
            with (out/"gpu_samples.csv").open("a") as gpu, (out/"console.log").open("a") as log:
                monitor=subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit","--format=csv,noheader,nounits","--loop=5"],stdout=gpu,stderr=log)
                try:
                    proc=subprocess.Popen(command(cfg,remote_root="/workspace/humanlm-cache",resume=resume,execution=execution),cwd=ROOT/cfg["runtime_overlay"],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                    for line in proc.stdout: log.write(line); log.flush(); print(line,end="",flush=True)
                    if proc.wait(): raise RuntimeError("Training failed; preserve latest full checkpoint and inspect private console.log")
                finally:
                    monitor.terminate(); monitor.wait(timeout=10)
        finally: (out/"trainer_pid.json").unlink(missing_ok=True)
    return {"run_id":cfg["run_id"],"latest_checkpoint":(out/"latest_checkpointed_iteration.txt").read_text().strip()}

def export(step):
    """Reuse the existing audited CPU merger and structural/delta checks unchanged."""
    cfg, _, _ = settings(); require_authorization(cfg,ROOT/cfg["authorization_file"])
    from .runpod_recovery import check_checkpoint
    check_checkpoint(Path("/workspace/humanlm-cache/runs")/cfg["run_id"],step,cfg)
    tree=ast.parse((ROOT/"infra/modal_checkpoint.py").read_text().replace("/cache", "/workspace/humanlm-cache"))
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="audit_checkpoint"); node.decorator_list=[]
    scope={"Path":Path,"subprocess":subprocess,"time":time,"volume":LocalVolume()}
    exec(compile(ast.Module(body=[node],type_ignores=[]),"existing_checkpoint_audit","exec"),scope)
    os.chdir(ROOT/cfg["runtime_overlay"])
    return scope["audit_checkpoint"](cfg,step)
