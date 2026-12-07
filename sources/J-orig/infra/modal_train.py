"""Bounded training stages; invoke through scripts/train.py with exact authorization."""
import json,os,subprocess,time
from pathlib import Path
import modal
from humanlm_project.io import read_json
from humanlm_project.credentials import project_environment
ROOT=Path(__file__).resolve().parents[1]
app=modal.App("cs329h-humanlm-training")
volume=modal.Volume.from_name("cs329h-humanlm-training",create_if_missing=modal.is_local(),version=2)
if modal.is_local():
    config=read_json(os.environ.get("HUMANLM_SCIENTIFIC_CONFIG",str(ROOT/"configs/gate_a.json")))
    from humanlm_project.training_runtime import require_authorization
    require_authorization(config,ROOT/config["authorization_file"]) # before any image/volume build
    execution=read_json(os.environ["HUMANLM_EXECUTION_CONFIG"]) if os.environ.get("HUMANLM_EXECUTION_CONFIG") else None
    if execution:
        from humanlm_project.training_runtime import require_execution_limits
        require_execution_limits(config,execution)
    platform_timeout=int((execution or config)["timeout_seconds"])
    platform_startup=int((execution or {}).get("startup_timeout_seconds",180))
    if not 1<=platform_timeout<=86400:raise ValueError("Modal timeout outside supported bound")
    platform_gpu_count=int(config["gpu_count"])
    platform_gpu_type=config["gpu_type"]
    if platform_gpu_count not in (4,8) or platform_gpu_type!="A100-80GB":raise ValueError("Only the audited A10080 four/eight-card resources are supported")
    env=project_environment(ROOT,required=("OPENROUTER_API_KEY",))
    if config.get("wandb",{}).get("mode")=="online" and env.get("WANDB_ENTITY")!=config["wandb"].get("entity"):
        raise RuntimeError("Project .env W&B entity differs from the frozen configuration")
    image=(modal.Image.from_registry("verlai/verl@sha256:ca9db41d4cc3a4510685e55961062851273c862d7f6c3e9752bcb85dbe5e31d8")
        .pip_install("modal==1.6.4","python-dotenv==1.2.1","litellm==1.111.0","datasets==4.8.5","polars==2.2.0","transformers==4.57.1","wandb==0.31.2")
        .add_local_dir(ROOT/config.get("runtime_overlay","artifacts/training-bootstrap/runtime-v6"),remote_path="/workspace/verl",copy=True)
        .add_local_dir(ROOT/"src",remote_path="/workspace/src",copy=True)
        .add_local_dir(ROOT/"data/training"/config["dataset_candidate"],remote_path="/workspace/data/"+config["dataset_candidate"],copy=True)
        .add_local_file(ROOT/"configs/training_judges.json",remote_path="/workspace/training_judges.json",copy=True)
        .add_local_file(ROOT/config.get("preflight_dir","artifacts/training-bootstrap")/"resolved_config.json",remote_path="/workspace/resolved_training.json",copy=True)
        .run_commands("pip install --no-deps -e /workspace/verl")
        .env({"PYTHONPATH":"/workspace/src:/workspace/verl:/workspace/verl/recipe","HF_HOME":"/cache/huggingface",
              "HUMANLM_GPU_COUNT":str(platform_gpu_count),"HUMANLM_GPU_TYPE":platform_gpu_type,"HUMANLM_FUNCTION_TIMEOUT":str(platform_timeout),"HUMANLM_STARTUP_TIMEOUT":str(platform_startup),"HUMANLM_INITIAL_MODEL":config["initial_model"],"HUMANLM_INITIAL_REVISION":config["initial_revision"],
              "WANDB_MODE":config.get("wandb",{}).get("mode","offline"),"WANDB_BASE_URL":env.get("WANDB_BASE_URL","https://api.wandb.ai"),"WANDB_DISABLE_CODE":"true","WANDB_LOG_MODEL":"false","WANDB_WATCH":"false","VLLM_CACHE_ROOT":"/cache/vllm","TORCHINDUCTOR_CACHE_DIR":"/cache/torchinductor"}))
    secret=modal.Secret.from_dict({k:v for k,v in {
        "OPENROUTER_API_KEY":env["OPENROUTER_API_KEY"],"HF_TOKEN":env.get("HF_TOKEN"),
        "WANDB_ENTITY":env.get("WANDB_ENTITY"),"WANDB_BASE_URL":env.get("WANDB_BASE_URL"),
        "WANDB_API_KEY":env.get("WANDB_API_KEY") or env.get("WANDB_TOKEN")}.items() if v})
else:
    platform_timeout=int(os.environ.get("HUMANLM_FUNCTION_TIMEOUT","1100"))
    platform_startup=int(os.environ.get("HUMANLM_STARTUP_TIMEOUT","60"))
    platform_gpu_count=int(os.environ.get("HUMANLM_GPU_COUNT","8"))
    platform_gpu_type=os.environ.get("HUMANLM_GPU_TYPE","A100-80GB")
    image=modal.Image.from_registry("verlai/verl@sha256:ca9db41d4cc3a4510685e55961062851273c862d7f6c3e9752bcb85dbe5e31d8")
    secret=modal.Secret.from_dict({"_HYDRATION_PLACEHOLDER":"unused"})
function_options=dict(image=image,gpu=f"{platform_gpu_type}:{platform_gpu_count}",cpu=8,memory=131072,timeout=platform_timeout,startup_timeout=platform_startup,retries=0,max_containers=1,volumes={"/cache":volume},secrets=[secret])
@app.function(**function_options)
def train(cfg,resume,stop_step,restart_at=None,execution=None):
    if not 1 <= stop_step <= cfg["execution_stop_step"]:raise ValueError("Stop step exceeds authorization")
    invocation_started=time.monotonic()
    import shutil
    from huggingface_hub import snapshot_download
    from humanlm_project.io import write_json,read_json
    from humanlm_project.training_runtime import command,require_execution_limits
    if execution:require_execution_limits(cfg,execution)
    limits=execution or cfg
    out=Path("/cache/runs")/cfg["run_id"];out.mkdir(parents=True,exist_ok=True)
    identity=out/"config.json"
    if identity.exists() and read_json(identity)!=cfg:raise RuntimeError("Run config collision")
    write_json(identity,cfg)
    attempts=out/"invocations.json";count=read_json(attempts)["count"] if attempts.exists() else 0
    from humanlm_project.training_runtime import require_remaining_invocation
    require_remaining_invocation(cfg,{"count":count},execution=execution)
    prior=read_json(attempts) if attempts.exists() else {"count":0}
    write_json(attempts,{"count":count+1,"previous":prior})
    if execution:write_json(out/f"execution_{count+1}.json",execution)
    write_json(out/"resolved_continuation.json",read_json("/workspace/resolved_training.json"));volume.commit()
    for name in ["train.parquet",cfg.get("validation_filename","val.parquet"),"manifest.json"]:
        target=Path("/cache/data")/cfg["dataset_candidate"]/name;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copyfile(Path("/workspace/data")/cfg["dataset_candidate"]/name,target)
    snapshot_download(cfg["initial_model"],revision=cfg["initial_revision"],local_dir=cfg["initial_model_local"])
    os.environ.update(HUMANLM_RUN_DIR=str(out),HUMANLM_RUN_ID=cfg["run_id"],HUMANLM_MODAL_VOLUME="cs329h-humanlm-training",
        HUMANLM_API_CAP=str(cfg["api_cap_usd"]),HUMANLM_API_MAX_REQUESTS=str(cfg.get("api_request_cap",0)),HUMANLM_JUDGES_CONFIG="/workspace/training_judges.json",
        HUMANLM_EXECUTION_STOP=str(stop_step),HUMANLM_EXECUTION_ATTEMPT=str(count+1),HUMANLM_RESUME_FROM=resume or "",HUMANLM_EXECUTION_DEADLINE=str(invocation_started+limits["timeout_seconds"]-20),
        HUMANLM_STEP_ESTIMATE_SECONDS=str(limits.get("estimated_step_seconds",120)),HUMANLM_SAVE_RESERVE_SECONDS=str(limits.get("checkpoint_reserve_seconds",220)),
        HUMANLM_VALIDATION_RESERVE_SECONDS=str(limits.get("validation_reserve_seconds",120)))
    if cfg.get("wandb",{}).get("mode")=="online":
        os.environ.update(WANDB_MODE="online",WANDB_PROJECT=cfg["wandb"]["project"],WANDB_RUN_ID=cfg["run_id"],WANDB_RESUME="allow",WANDB_DIR=str(out),WANDB_DISABLE_CODE="true",WANDB_LOG_MODEL="false",WANDB_WATCH="false",WANDB_INIT_TIMEOUT="20")
    cluster=Path("/workspace/verl/recipe/humanlm/cluster_config.sh")
    cluster.write_text('export ENV_FILE=/dev/null\nexport DATASET_DIR=/cache/data\nexport MODEL_PATH='+cfg["initial_model_local"]+'\nexport CACHE_DIR=/cache/verl_cache\nexport OUTPUT_DIR='+str(out)+'\n')
    if execution and execution.get("native_gpu_forward_step"):
        subprocess.run(["python","-m","humanlm_project.checkpoint_forward","--run-dir",str(out),"--step",str(execution["native_gpu_forward_step"])],cwd="/workspace/verl",check=True,timeout=120);volume.commit()
    # Exact imports and hardware check happen here, before paid reward requests.
    subprocess.run(["python","-c",f"import torch,ray,vllm; from verl.workers.fsdp_workers import ActorRolloutRefWorker; from recipe.humanlm.reward_function import HumanLMRewardManager; assert torch.cuda.device_count()=={int(cfg['gpu_count'])}; print(torch.__version__,vllm.__version__)"],cwd="/workspace/verl",check=True)
    phases=[(resume,stop_step)]
    if restart_at is not None:
        if resume or not 1<=restart_at<stop_step:raise ValueError("Invalid explicit restart boundary")
        phases=[(None,restart_at),(str(out/f"global_step_{restart_at}"),stop_step)]
    with (out/"console.log").open("a") as log, (out/"gpu_samples.csv").open("a") as gpu_log:
        monitor=subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw,power.limit","--format=csv,noheader,nounits","--loop=5"],stdout=gpu_log,stderr=log)
        try:
            for current_resume,current_stop in phases:
                os.environ["HUMANLM_EXECUTION_STOP"]=str(current_stop)
                print(f"TRAIN_PHASE resume={current_resume} stop={current_stop}",flush=True)
                proc=subprocess.Popen(command(cfg,resume=current_resume,execution=execution),cwd="/workspace/verl",stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                for line in proc.stdout:
                    log.write(line);log.flush();print(line,end="",flush=True)
                if proc.wait()!=0:raise RuntimeError("Trainer failed; see private console log")
                volume.commit()
                if restart_at is not None and current_stop==restart_at:
                    if not (out/f"global_step_{restart_at}"/"actor").exists():raise RuntimeError("Restart checkpoint missing")
                    subprocess.run(["ray","stop","--force"],check=True,timeout=90)
        finally:
            monitor.terminate()
            try:monitor.wait(timeout=10)
            except subprocess.TimeoutExpired:monitor.kill();monitor.wait()
            volume.commit()
    return {"run_id":cfg["run_id"],"output":str(out),"status":"trainer_returned"}
@app.function(image=image,cpu=2,memory=4096,timeout=120,startup_timeout=120,retries=0,max_containers=1,volumes={"/cache":volume},secrets=[secret])
def cpu_probe(resolved_config):
    data_config=resolved_config["data"]
    from humanlm_project.io import write_json
    import shutil
    from huggingface_hub import snapshot_download
    for key in ("train_files","val_files"):
        paths=data_config[key] if isinstance(data_config[key],list) else [data_config[key]]
        for value in paths:
            target=Path(value);source=Path("/workspace/data")/target.relative_to("/cache/data")
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():shutil.copyfile(source,target)
    model_path=resolved_config["actor_rollout_ref"]["model"]["path"]
    if not (Path(model_path)/"tokenizer_config.json").exists():
        snapshot_download(os.environ["HUMANLM_INITIAL_MODEL"],revision=os.environ["HUMANLM_INITIAL_REVISION"],local_dir=model_path,allow_patterns=["*.json","tokenizer*","*.jinja","merges.txt","vocab*"])
    required=["/workspace/verl/recipe/humanlm/reward_function.py",str(Path("/workspace/data")/Path(data_config["train_files"]).relative_to("/cache/data")),"/workspace/training_judges.json"]
    checks={p:Path(p).exists() for p in required}
    if not all(checks.values()):raise RuntimeError("Missing image assets")
    if not os.environ.get("OPENROUTER_API_KEY"):raise RuntimeError("Secret hydration missing")
    os.chdir("/workspace/verl")
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer
    from recipe.humanlm.state_dataset import StateDataset
    from humanlm_project.training_runtime import load_training_tokenizer
    from verl.utils.config import omega_conf_to_dataclass
    tokenizer=load_training_tokenizer(model_path,False,resolved_config["actor_rollout_ref"]["model"]["custom_chat_template"])
    policy_cfg=omega_conf_to_dataclass(OmegaConf.create(resolved_config["actor_rollout_ref"]["model"]))
    if policy_cfg.tokenizer.chat_template != tokenizer.chat_template:raise RuntimeError("Driver/policy chat template mismatch")
    dataset=StateDataset([data_config["train_files"]],tokenizer,OmegaConf.create(data_config))
    import torch
    from vllm import SamplingParams
    from vllm.v1.sample.logits_processor import BatchUpdate,MoveDirectionality,_load_logitsprocs_by_fqcns
    from humanlm_project.vllm_no_repeat import HumanLMNoRepeat
    from transformers import NoRepeatNGramLogitsProcessor
    assert _load_logitsprocs_by_fqcns(["humanlm_project.vllm_no_repeat:HumanLMNoRepeat"])[0] is HumanLMNoRepeat
    proc=HumanLMNoRepeat(None,torch.device("cpu"),False)
    tokens=[1,2,3,4,1,2,3];params=SamplingParams(max_tokens=10,extra_args={"humanlm_no_repeat_ngram_size":4})
    proc.update_state(BatchUpdate(batch_size=2,removed=[],added=[(0,params,tokens,[]),(1,SamplingParams(max_tokens=10),tokens,[])],moved=[]))
    logits=proc.apply(torch.zeros(2,10));oracle=NoRepeatNGramLogitsProcessor(4)(torch.tensor([tokens]),torch.zeros(1,10))[0]
    assert torch.equal(logits[0],oracle) and torch.isfinite(logits[1]).all()
    proc.update_state(BatchUpdate(batch_size=2,removed=[],added=[],moved=[(0,1,MoveDirectionality.SWAP)]))
    moved=proc.apply(torch.zeros(2,10));assert torch.equal(moved[1],oracle) and torch.isfinite(moved[0]).all()
    val=StateDataset([data_config["val_files"]],tokenizer,OmegaConf.create(data_config))
    valrow=val[0];assert valrow["extra_info"]["state_name"]=="response"
    n=dataset._original_len
    task_samples=[]
    for k in range(len(dataset.state_names)):
        row=dataset[k*n]
        task_samples.append({"task":row["extra_info"]["state_name"],"input_tokens":len(row["raw_prompt_ids"])})
    result={"dataset_len":len(dataset),"original_rows":n,"task_samples":task_samples,"remote_import":"passed","assets":checks,"secret_present":bool(os.environ.get("OPENROUTER_API_KEY")),"gpu_requested":False,"vllm_no_repeat_oracle":"passed","vllm_adapter_reorder":"passed","validation_native_tokens":len(valrow["raw_prompt_ids"])}
    if os.environ.get("WANDB_MODE")=="online":
        import wandb
        from humanlm_project.wandb_support import initialize_official_wandb,log_official_wandb
        project=resolved_config["trainer"]["project_name"]
        probe_id=resolved_config["trainer"]["experiment_name"]+"-cpu-probe"
        os.environ.update(WANDB_RUN_ID=probe_id,WANDB_RESUME="allow",WANDB_DISABLE_CODE="true",WANDB_LOG_MODEL="false",WANDB_WATCH="false")
        connected=initialize_official_wandb(wandb,project,probe_id,os.environ.get("WANDB_ENTITY"),{})
        result["wandb_online_probe"]={"connected":connected,"gpu_requested":False,"sdk_version":wandb.__version__}
        if connected:
            log_official_wandb(wandb,{"preflight/connected":1,"preflight/gpu_requested":0},0)
            result["wandb_online_probe"]["url"]=wandb.run.url
            wandb.finish()
    write_json("/cache/probes/modal_binding_check.json",result)
    volume.commit()
    return result

@app.local_entrypoint()
def main(probe:bool=False):
    if probe:
        result=cpu_probe.remote(read_json(ROOT/config.get("preflight_dir","artifacts/training-bootstrap")/"resolved_config.json"))
        from humanlm_project.io import write_json
        write_json(ROOT/config.get("preflight_dir","artifacts/training-bootstrap")/"modal_cpu_probe.json",result)
    else:
        if execution and execution["timeout_seconds"]!=function_options["timeout"]:raise RuntimeError("Operational timeout must match actual Modal function limit")
        result=train.remote(config,os.environ.get("HUMANLM_REQUESTED_RESUME") or None,int(os.environ["HUMANLM_REQUESTED_STOP"]),int(os.environ["HUMANLM_RESTART_AT"]) if os.environ.get("HUMANLM_RESTART_AT") else None,execution)
    print(json.dumps(result))
