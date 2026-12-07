"""Small safety adapter around the official VERL W&B logger; no raw data upload."""
import os
from pathlib import Path
from .io import append_jsonl,read_json

def event(kind,**values):
    out=os.environ.get("HUMANLM_RUN_DIR")
    if out:append_jsonl(Path(out)/"monitor_events.jsonl",{"event":kind,**values})

def safe_tracking_config(config):
    result={"algorithm":config.get("algorithm",{}),"trainer":{k:config.get("trainer",{}).get(k) for k in ("total_training_steps","n_gpus_per_node","nnodes","project_name","experiment_name")},"data":{k:config.get("data",{}).get(k) for k in ("train_batch_size","val_batch_size","max_prompt_length","max_response_length","seed")}}
    actor=config.get("actor_rollout_ref",{})
    result["model"]={k:actor.get("model",{}).get(k) for k in ("path","use_remove_padding","enable_gradient_checkpointing")}
    result["optimizer"]=actor.get("actor",{}).get("optim",{})
    result["rollout"]={k:actor.get("rollout",{}).get(k) for k in ("n","temperature","response_length","val_kwargs")}
    out=os.environ.get("HUMANLM_RUN_DIR")
    if out and (Path(out)/"config.json").exists():
        run=read_json(Path(out)/"config.json")
        result["project_identity"]={k:run.get(k) for k in ("run_id","initial_model","initial_revision","dataset_candidate","seed","gpu_type","gpu_count","schedule_horizon_steps","runtime_overlay")}
    return result

def verify_private_project(wandb,entity,project):
    import requests
    import json
    response=requests.post(os.environ.get("WANDB_BASE_URL","https://api.wandb.ai").rstrip("/")+"/graphql",auth=("api",os.environ["WANDB_API_KEY"]),headers={"User-Agent":"W&B Public Client "+wandb.__version__,"Use-Admin-Privileges":"true"},json={"query":"query { project(name: "+json.dumps(project)+", entityName: "+json.dumps(entity)+") { name access } }"},timeout=(5,10))
    response.raise_for_status()
    project_data=response.json().get("data",{}).get("project")
    if not project_data or project_data.get("access")!="PRIVATE":raise RuntimeError("A verified private W&B project is required")
    return project_data

def initialize_official_wandb(wandb,project,name,entity,config,settings=None):
    try:
        # Never fall back to a different entity, account, project or public destination.
        if not entity:raise RuntimeError("WANDB_ENTITY must be explicitly selected")
        verify_private_project(wandb,entity,project)
        wandb.init(project=project,name=name,entity=entity,config=safe_tracking_config(config or {}),settings=settings or wandb.Settings(init_timeout=20,disable_code=True,disable_git=True,console="off"))
        wandb.define_metric("trainer/global_step")
        wandb.define_metric("*",step_metric="trainer/global_step")
        event("wandb_online",url=wandb.run.url)
        return True
    except Exception as exc:
        event("wandb_unavailable",error_type=type(exc).__name__)
        return False

def log_official_wandb(wandb,data,step):
    try:
        # Upload order is independent of trainer step; replayed steps remain visible.
        wandb.log({**data,"trainer/global_step":step})
    except Exception as exc:event("wandb_log_unavailable",global_step=step,error_type=type(exc).__name__)
