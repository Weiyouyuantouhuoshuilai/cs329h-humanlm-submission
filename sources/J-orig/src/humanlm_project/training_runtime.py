"""Build a private runtime overlay; upstream checkouts remain untouched."""
import argparse,ast,hashlib,json,os,shutil,subprocess
from pathlib import Path
from .io import read_json,write_json,digest
ROOT=Path(__file__).resolve().parents[2]
VERL_SHA="32705dc135c9a4a06f359361b3d394610ad07e0c"
def require_authorization(config,path):
    a=read_json(path)
    if a.get("scope")!=config.get("authorization_scope","gate-a") or a.get("config_sha256")!=digest(config) or a.get("approved") is not True:
        raise RuntimeError("Missing/mismatched explicit stage authorization")
    if a["cap_usd"]<config["budget_request"]["total_cap_usd"]:raise RuntimeError("Insufficient authorized cap")
    return a

def require_remote_probe(path,source_hash):
    p=read_json(path)
    if p.get("remote_import")!="passed" or p.get("binding_fingerprint",p.get("infra_sha256"))!=source_hash or p.get("secret_present") is not True or not all(p.get("assets",{}).values()) or not p.get("assets"):
        raise RuntimeError("Run CPU-only Modal probe for this interface before requesting GPUs")
    return p

def resolve_chat_template(value):
    if value is None:return None
    if "{{" in value or "{%" in value:return value
    return Path(value).read_text()

def load_training_tokenizer(local_path,trust_remote_code,template_path):
    from verl.utils import hf_tokenizer
    tokenizer=hf_tokenizer(local_path,trust_remote_code=trust_remote_code)
    if template_path:
        tokenizer.chat_template=resolve_chat_template(template_path)
    return tokenizer

def replace_once(text,old,new):
    if text.count(old)!=1:raise RuntimeError(f"Patch anchor mismatch: {old[:70]}")
    return text.replace(old,new,1)
def build(destination, *, verl_source=None, recipe_source=None):
    dest=Path(destination);v=Path(verl_source) if verl_source else ROOT/"external/verl-humanlm"
    if subprocess.check_output(["git","-C",str(v),"rev-parse","HEAD"],text=True).strip()!=VERL_SHA:raise RuntimeError("VERL pin mismatch")
    if dest.exists():raise RuntimeError("Runtime destination exists; choose a new build directory")
    shutil.copytree(v,dest,ignore=shutil.ignore_patterns(".git","__pycache__"))
    recipe=dest/"recipe/humanlm"
    shutil.copytree(Path(recipe_source) if recipe_source else ROOT/"external/humanlm/humanlm_train/verl-recipe-humanlm/humanlm",recipe)
    # Keep original metric renderer/module, replace only execution entrypoint.
    metric=recipe/"metrics/state_reward.py"
    with metric.open("a") as f:f.write("\n# Project transport/parser adapter; original rubric retained above.\nfrom humanlm_project.training_reward import compute_batch_score\n")
    response_metric=recipe/"metrics/state_reward_on_response.py"
    with response_metric.open("a") as f:f.write("\nfrom humanlm_project.training_reward import compute_response_state_score as compute_score\n")
    reward=recipe/"reward_function.py";s=reward.read_text()
    # Preserve the weekend native outer retry count (10).
    s=replace_once(s,'                    return 0.0','                    raise RuntimeError("Reward retries exhausted; abort instead of fake zero") from e')
    # Disable raw training sample log and worker-level W&B writes. Trainer aggregates metrics.
    s=s.replace('f"| ground_truth {ground_truth[0]} | all_valid_rate {valid_mask.float().mean().item()}\\n| prompts {prompts[0]}"','f"| all_valid_rate {valid_mask.float().mean().item()}"')
    s=s.replace('f"\\n| state_name {counts}\\n| generation {generations[0]}\\n| generation_fields {generation_fields[0]}\\n"','f"\\n| state_name {counts}\\n"')
    s=s.replace('wandb.log(log_weighted_scores_by_field_metric, step=global_step, commit=False)','pass  # single trainer logging owner')
    s=replace_once(s,'wandb.init(project=project, id=run_id, resume="allow", reinit=True)','pass  # trainer alone owns W&B initialization')
    reward.write_text(s)
    agent=recipe/"humanlm_agent_loop.py";s=agent.read_text()
    s=replace_once(s,'self.config.actor_rollout_ref.rollout.get("no_repeat_ngram_size", 0)','(4 if is_val else 0)')
    # is_val is passed by dataset as a batch kwarg; actual propagation must be checked in GPU smoke.
    old='            from recipe.humanlm.no_repeat_ngram import NoRepeatNGramLogitsProcessor\n            sampling_params = {\n                **sampling_params,\n                "logits_processors": [NoRepeatNGramLogitsProcessor(no_repeat_ngram_size)]\n            }'
    new='            sampling_params = {**sampling_params,"extra_args":{**sampling_params.get("extra_args",{}),"humanlm_no_repeat_ngram_size":no_repeat_ngram_size}}'
    s=replace_once(s,old,new)
    agent.write_text(s)
    trainer=dest/"verl/trainer/ppo/ray_trainer.py";s=trainer.read_text()
    s=s.replace('is_last_step = self.global_steps >= self.total_training_steps',
        'from humanlm_project.training_runtime import end_execution_step\n                is_last_step = end_execution_step(self.global_steps,self.total_training_steps,self.max_steps_duration)')
    s=replace_once(s,'                logger.log(data=metrics, step=self.global_steps)',
        '                from humanlm_project.training_monitor import observe_step\n                observe_step(metrics, batch, self.global_steps)\n                logger.log(data=metrics, step=self.global_steps)')
    s=replace_once(s,"                            or self.global_steps % self.config.trainer.save_freq == 0", "                            or self.global_steps % self.config.trainer.save_freq == 0\n                            or self.global_steps in self.config.trainer.get('checkpoint_steps',[])")
    old="                if self.config.trainer.test_freq > 0 and (\n                    is_last_step or self.global_steps % self.config.trainer.test_freq == 0\n                ):"
    new="                evaluation_steps=self.config.trainer.get('evaluation_steps',[])\n                if (self.global_steps in evaluation_steps) or (not evaluation_steps and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)):"
    s=replace_once(s,old,new)
    trainer.write_text(s)
    launch=recipe/"train_rl_humanlm.sh";s=launch.read_text().replace("set -x","set +x")
    s=s.replace('source "$ENV_FILE"','true # Credentials injected via environment; never source/trace secrets')
    # Invocation overrides appended last; no auto-resume, implicit upload or variable batch size.
    launch.write_text(s)
    driver=dest/"verl/trainer/main_ppo.py";s=driver.read_text()
    s=replace_once(s,"        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)","        from humanlm_project.training_runtime import load_training_tokenizer\n        tokenizer = load_training_tokenizer(local_path,trust_remote_code,config.actor_rollout_ref.model.get('custom_chat_template'))")
    driver.write_text(s)
    model_cfg=dest/"verl/workers/config/model.py";s=model_cfg.read_text()
    s=replace_once(s,"        if self.custom_chat_template is not None:","        if self.custom_chat_template is not None:\n            template_content = self.custom_chat_template\n            from pathlib import Path\n            if '\\n' not in self.custom_chat_template and len(self.custom_chat_template)<1024 and Path(self.custom_chat_template).is_file():\n                template_content = Path(self.custom_chat_template).read_text()")
    s=s.replace(".chat_template = self.custom_chat_template",".chat_template = template_content")
    model_cfg.write_text(s)
    worker=dest/"verl/workers/fsdp_workers.py";s=worker.read_text()
    s=replace_once(s,"import os\n","import os\nfrom humanlm_project.training_runtime import resolve_chat_template\n")
    for target in ("processor","tokenizer"):
        old=f"self.{target}.chat_template = self.config.model.custom_chat_template"
        if s.count(old)!=2:raise RuntimeError("Worker template anchors changed")
        s=s.replace(old,f"self.{target}.chat_template = resolve_chat_template(self.config.model.custom_chat_template)")
    worker.write_text(s)
    for p in [reward,agent,trainer,metric,driver,model_cfg,worker]:compile(p.read_text(),str(p),"exec")
    write_json(dest/"project_overlay.json",{"verl_commit":VERL_SHA,"upstream_files_modified_only_in_copy":True,
        "patched_sha256":{str(p.relative_to(dest)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [reward,agent,trainer,metric,launch,driver,model_cfg,worker]},
        "gpu_validation":"PENDING","evaluation_no_repeat_propagation":"PENDING runtime is_val kwarg check"})
    return dest
def command(config,remote_root="/cache",resume=None,execution=None):
    c=config;run=c["run_id"]
    if "/" in run or ".." in run:raise ValueError("Unsafe run ID")
    if resume and not Path(resume).is_relative_to(Path(remote_root)/"runs"/run):raise ValueError("Cross-run resume forbidden")
    data=f"{remote_root}/data/{c['dataset_candidate']}"
    validation_file=c.get("validation_filename","val.parquet");validation_size=c.get("validation_size",3)
    out=f"{remote_root}/runs/{run}"
    overrides=[
        f"data.train_files={data}/train.parquet",f"data.val_files={data}/{validation_file}",
        "data.train_batch_size=32",f"data.val_size={validation_size}","data.validation_shuffle=False",
        f"data.seed={c['seed']}",
        f"actor_rollout_ref.model.path={c['initial_model_local']}",
        f"trainer.total_training_steps={c['schedule_horizon_steps']}",
        "trainer.resume_mode="+("resume_path" if resume else "disable"),
        f"trainer.default_local_dir={out}","trainer.default_hdfs_dir=null",
        "trainer.log_val_generations=0","trainer.rollout_data_dir=null",
        "trainer.logger="+("[console,wandb]" if c.get("wandb",{}).get("mode")=="online" else "[console]"),"trainer.save_freq=2","trainer.test_freq=-1",
        "trainer.max_actor_ckpt_to_keep="+("null" if c.get("max_actor_ckpt_to_keep",2) is None else str(c.get("max_actor_ckpt_to_keep",2))),
        "reward_model.reward_kwargs.eval_push_to_hub=null",
        f"trainer.n_gpus_per_node={c['gpu_count']}",
        "actor_rollout_ref.rollout.engine_kwargs.vllm={}",
        "++actor_rollout_ref.rollout.engine_kwargs.vllm.logits_processors=[humanlm_project.vllm_no_repeat:HumanLMNoRepeat]",
    ]
    if execution:
        require_execution_limits(c,execution)
        overrides.extend([f"trainer.save_freq={execution['checkpoint_frequency']}",f"trainer.test_freq={execution['validation_frequency']}",f"trainer.validation_data_dir={out}/validation",
            "++reward_model.reward_kwargs.val_metrics.response.state_reward_on_response={weight:0.0,kwargs:{config_path:./recipe/humanlm/state_config/sebvgc.json,model:anthropic/claude-haiku-4-5,temperature:0}}"])
    if execution and "evaluation_steps" in execution:
        overrides.append("++trainer.evaluation_steps="+json.dumps(execution["evaluation_steps"],separators=(",",":")))
    if execution and "checkpoint_steps" in execution:
        overrides.append("++trainer.checkpoint_steps="+json.dumps(execution["checkpoint_steps"],separators=(",",":")))
    if c.get("wandb",{}).get("mode")=="online":
        overrides.extend(["trainer.project_name="+c["wandb"]["project"],"trainer.experiment_name="+run])
    if resume:overrides.append("trainer.resume_from_path="+resume)
    return ["bash","recipe/humanlm/train_rl_humanlm.sh",",".join(str(i) for i in range(c["gpu_count"])),"reddit","train_humanlm",resume or "","base",*overrides]
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--destination",required=True)
    print(build(p.parse_args().destination))


def require_remaining_invocation(config,state,execution=None):
    """Host preflight blocks exhausted runs before any GPU container allocation."""
    if execution:require_execution_limits(config,execution)
    if state is None:
        if execution and execution.get("expected_prior_invocations",0)!=0:raise RuntimeError("Continuation invocation history mismatch")
        return
    count=state.get("count")
    if isinstance(count,bool) or not isinstance(count,int) or count<0:raise RuntimeError("Invalid remote invocation counter")
    if count>=(execution or config)["max_remote_invocations"]:raise RuntimeError("GPU invocation cap reached; no new GPU container will be launched")
    if execution and "expected_prior_invocations" in execution and count!=execution["expected_prior_invocations"]:raise RuntimeError("Reconcile billing and update continuation manifest before another GPU allocation")


def require_execution_limits(config,execution):
    if execution["scientific_config_sha256"]!=digest(config) or execution["run_id"]!=config["run_id"]:raise RuntimeError("Execution/science identity mismatch")
    if execution["cap_usd"]>config["budget_request"]["total_cap_usd"]:raise RuntimeError("Execution exceeds financial authorization")
    bound=sum(execution[k] for k in ("prior_gpu_seconds_ceiling","startup_failure_reserved_seconds","timeout_seconds","startup_timeout_seconds"))
    if bound>config["budget_request"]["gpu_max_seconds"]:raise RuntimeError("Aggregate GPU time cap exceeded")
    if execution["prior_gpu_seconds_ceiling"]<execution["prior_metered_gpu_seconds"]:raise RuntimeError("Prior GPU time understated")
    if execution["model_data_optimizer_horizon_changed"] is not False:raise RuntimeError("Continuation changes scientific configuration")
    return execution


def end_execution_step(step,horizon,max_step_seconds,now=None):
    import time
    if os.environ.get("HUMANLM_COMPUTE_BACKEND")=="runpod" and (Path(os.environ["HUMANLM_RUN_DIR"])/"STOP_AFTER_STEP").exists():return True
    if step>=horizon or step>=int(os.environ["HUMANLM_EXECUTION_STOP"]):return True
    deadline=os.environ.get("HUMANLM_EXECUTION_DEADLINE")
    if not deadline:return False
    remaining=float(deadline)-(time.monotonic() if now is None else now)
    estimate=float(os.environ.get("HUMANLM_STEP_ESTIMATE_SECONDS",120))
    reserve=2*max(estimate,max_step_seconds)+float(os.environ.get("HUMANLM_SAVE_RESERVE_SECONDS",220))+float(os.environ.get("HUMANLM_VALIDATION_RESERVE_SECONDS",120))+20
    return remaining<=reserve


def binding_fingerprint(root,config,execution):
    root=Path(root);runtime=root/config.get("runtime_overlay","artifacts/training-bootstrap/runtime-v6")
    bootstrap=root/config.get("preflight_dir","artifacts/training-bootstrap")
    identity=read_json(bootstrap/"preflight_identity.json")
    if identity["scientific_config_sha256"]!=digest(config) or identity["execution_sha256"]!=digest(execution):raise RuntimeError("Run matching preflight for this configuration before remote work")
    files=[root/"infra/modal_train.py",root/"configs/training_judges.json",bootstrap/"resolved_config.json",bootstrap/"preflight_identity.json"]
    files+=list((root/"src/humanlm_project").rglob("*.py"))+list((root/"src/humanlm_project/assets").glob("*"))
    files+=list((runtime/"recipe/humanlm").rglob("*"))
    for relative in ("verl/trainer/ppo/ray_trainer.py","verl/trainer/main_ppo.py","verl/workers/config/model.py","verl/workers/fsdp_workers.py","verl/utils/tracking.py"):
        files.append(runtime/relative)
    hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file() and p.suffix in (".py",".json",".yaml",".jinja",".txt",".sh")}
    return digest({"scientific_config":config,"execution":execution,"sources":hashes})
