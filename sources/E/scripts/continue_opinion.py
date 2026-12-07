"""Explicit fork of completed276-step training; CPU preparation by default, never auto-resume another run."""
import argparse,contextlib,datetime,fcntl,hashlib,json,os,signal,subprocess,sys,tempfile,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'evaluation'),str(ROOT/'scripts')]
from humanlm_project.io import read_json,write_json,digest
from humanlm_project.training_runtime import command,require_authorization
from humanlm_project.runpod_runtime import environment,source_identity
from humanlm_project.runpod_recovery import check_checkpoint
from score_rq1_direct import total_cost as baseline_cost
CONFIG=ROOT/'configs/continuation/opinion_550.json'
def costs(cfg):
 out=Path('/workspace/humanlm-cache/runs')/cfg['run_id']
 def usd(p):return sum(e['actual_usd'] if e.get('actual_usd') is not None else e['reserved_usd'] for e in read_json(p).get('entries',[])) if p.exists() else 0
 extra=sum(usd(p) for p in out.glob('**/api_budget.json'))+usd(ROOT/cfg['preflight_dir']/'evaluation_gpu_budget.json')
 return baseline_cost()+extra

def argv(cfg,resume):
 # The general official-run cross-run guard stays intact. Only this explicit, pinned parent fork is allowed.
 parent=Path(cfg['parent_checkpoint']);out=Path('/workspace/humanlm-cache/runs')/cfg['run_id'];resume=Path(resume)
 assert resume==parent or resume.parent==out and 276<int(resume.name.removeprefix('global_step_'))<cfg['schedule_horizon_steps']
 cmd=command(cfg,remote_root='/workspace/humanlm-cache',resume=None,execution=None)
 parent_resolved=read_json(parent.parent/'resolved_continuation.json')
 cmd.extend(['++actor_rollout_ref.rollout.engine_kwargs.stop='+json.dumps(parent_resolved['actor_rollout_ref']['rollout']['engine_kwargs']['stop'],separators=(',',':')),'++reward_model.reward_kwargs.val_metrics.response.state_reward_on_response={weight:0.0,kwargs:{config_path:./recipe/humanlm/state_config/sebvgc.json,model:anthropic/claude-haiku-4-5,temperature:0}}'])
 cmd.extend(['trainer.resume_mode=resume_path','trainer.resume_from_path='+str(resume),'trainer.del_local_ckpt_after_load=False','trainer.val_before_train=False','trainer.save_freq='+str(cfg['checkpoint_frequency']),'trainer.max_actor_ckpt_to_keep=1','trainer.test_freq=-1','++trainer.evaluation_steps=[]','++trainer.checkpoint_steps='+json.dumps(cfg['validation_evaluation_steps'],separators=(',',':')),'trainer.validation_data_dir='+str(out/'validation')])
 return cmd

def resolve(cfg,resume):
 from hydra import compose,initialize_config_dir
 from omegaconf import OmegaConf
 runtime=ROOT/cfg['runtime_overlay']
 with tempfile.TemporaryDirectory() as td:
  td=Path(td);capture=td/'args.json';shim=td/'python3'
  shim.write_text('#!'+sys.executable+'\nimport json,os,sys\nfrom pathlib import Path\nassert sys.argv[1:3]==["-m","verl.trainer.main_ppo"]\nPath(os.environ["HUMANLM_ARGS_CAPTURE"]).write_text(json.dumps(sys.argv[3:]))\n');shim.chmod(0o700)
  cluster=td/'cluster.sh';cluster.write_text('export ENV_FILE=/dev/null\nexport DATASET_DIR=/workspace/humanlm-cache/data\nexport MODEL_PATH='+cfg['initial_model_local']+'\nexport CACHE_DIR=/workspace/humanlm-cache/verl_cache\nexport OUTPUT_DIR=/workspace/humanlm-cache/runs/'+cfg['run_id']+'\n')
  subprocess.run(argv(cfg,resume),cwd=runtime,env={**os.environ,'PATH':str(td)+':'+os.environ['PATH'],'CLUSTER_CONFIG':str(cluster),'HUMANLM_ARGS_CAPTURE':str(capture)},stdout=subprocess.DEVNULL,check=True)
  overrides=read_json(capture)
 with initialize_config_dir(config_dir=str(runtime/'verl/trainer/config'),version_base=None):resolved=OmegaConf.to_container(compose(config_name='ppo_trainer',overrides=overrides),resolve=True)
 assert resolved['algorithm']['adv_estimator']=='grpo' and resolved['data']['train_batch_size']==32 and resolved['actor_rollout_ref']['rollout']['n']==4 and resolved['trainer']['n_gpus_per_node']==8 and resolved['trainer']['total_training_steps']==cfg['schedule_horizon_steps']
 assert resolved['trainer']['resume_mode']=='resume_path' and resolved['trainer']['resume_from_path']==str(resume) and resolved['trainer']['del_local_ckpt_after_load'] is False
 assert resolved['actor_rollout_ref']['model']['path']==cfg['initial_model_local'] # Keep the original KL anchor; actor weights come from full checkpoint.
 return resolved

def prepare(cfg):
 parent=read_json(ROOT/'configs/runpod/opinion_joint.json');assert digest(parent)==cfg['parent_config_sha256'];identity=source_identity();assert identity['sha256']==cfg['parent_source_sha256']
 check_checkpoint(Path(cfg['parent_checkpoint']).parent,276,parent)
 resolved=resolve(cfg,cfg['parent_checkpoint']);old=read_json(Path(cfg['parent_checkpoint']).parent/'resolved_continuation.json')
 def flat(x,prefix=''):
  if isinstance(x,dict):return {k:v for name,value in x.items() for k,v in flat(value,prefix+'.'+name if prefix else name).items()}
  return {prefix:x}
 before,after=flat(old),flat(resolved);diff={k:{'parent':before.get(k),'child':after.get(k)} for k in sorted(before.keys()|after.keys()) if before.get(k)!=after.get(k)}
 # Fail rather than accidentally change a training algorithm/model/data leaf.
 allowed={'trainer.total_training_steps','trainer.resume_from_path','trainer.default_local_dir','trainer.experiment_name','trainer.save_freq','trainer.max_actor_ckpt_to_keep','trainer.validation_data_dir','trainer.checkpoint_steps'}
 assert set(diff)<=allowed,dict(diff)
 dest=ROOT/cfg['preflight_dir'];write_json(dest/'resolved_750.json',resolved);write_json(dest/'resolved_diff.json',diff)
 proof={'passed':True,'config_sha256':digest(cfg),'parent_source_sha256':identity['sha256'],'parent_checkpoint_structure_verified':True,'resume_mode':'explicit full state from276','entrypoint_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'resolved_diff':diff,'paid_actions_started':False,'gpu_training_started':False};write_json(dest/'cpu_preflight.json',proof)
 print(json.dumps(proof));return proof

def execute(cfg,resume_step):
 pause=Path("/workspace/humanlm-cache/runs")/cfg["run_id"]/"user_pause_request.json"
 if pause.exists():raise RuntimeError("Training paused by user; fresh explicit authorization is required before clearing the pause receipt")
 auth=require_authorization(cfg,ROOT/cfg['authorization_file']);assert auth['cumulative_cap_usd']==cfg['cumulative_budget_cap_usd']==1250 and auth['new_stage_window_hours']==10
 proof=prepare(cfg);out=Path('/workspace/humanlm-cache/runs')/cfg['run_id'];out.mkdir(exist_ok=True)
 resume=Path(cfg['parent_checkpoint']) if resume_step is None else out/f'global_step_{resume_step}'
 if resume_step is not None:check_checkpoint(out,resume_step,cfg)
 assert not (out/'config.json').exists() or read_json(out/'config.json')==cfg
 if resume_step is None:assert not any(out.glob('global_step_*')),'An existing child requires explicit --resume-step'
 with (out/'trainer.lock').open('a') as lock,(Path(cfg['parent_checkpoint']).parent/'trainer.lock').open('a') as parent_lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(parent_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  clock_path=out/'stage_clock.json';current=costs(cfg)
  if clock_path.exists():clock=read_json(clock_path)
  else:clock={'first_execution_unix':time.time(),'prior_total_upper_usd':current};write_json(clock_path,clock)
  remaining=cfg['schedule_horizon_steps']-(resume_step if resume_step is not None else 276)
  required=remaining*(80.645018116/3600*17.72+.118)+315
  assert current+required<=cfg['cumulative_budget_cap_usd'],'Insufficient aggregate headroom; refresh estimate/authorization before starting'
  deadline=clock['first_execution_unix']+cfg['wall_clock_limit_hours']*3600;assert deadline-time.time()>1800
  env=environment();env['PATH']='/workspace/humanlm-env/bin:'+env.get('PATH','');env.update(HUMANLM_RUN_DIR=str(out),HUMANLM_RUN_ID=cfg['run_id'],HUMANLM_API_CAP=str(cfg['api_cap_usd']),HUMANLM_API_MAX_REQUESTS=str(cfg['api_request_cap']),HUMANLM_EXECUTION_STOP=str(cfg['execution_stop_step']),HUMANLM_EXECUTION_ATTEMPT='1' if resume_step is None else str(resume_step),HUMANLM_RESUME_FROM=str(resume),HUMANLM_EXECUTION_DEADLINE=str(time.monotonic()+deadline-time.time()-3600),HUMANLM_STEP_ESTIMATE_SECONDS='90',HUMANLM_SAVE_RESERVE_SECONDS='220',HUMANLM_VALIDATION_RESERVE_SECONDS='0',HUMANLM_JUDGES_CONFIG=str(ROOT/'configs/training_judges.json'),WANDB_MODE='online',WANDB_PROJECT=cfg['wandb']['project'],WANDB_RUN_ID=cfg['run_id'],WANDB_RESUME='allow',WANDB_DIR=str(out),WANDB_DISABLE_CODE='true',WANDB_LOG_MODEL='false',WANDB_WATCH='false')
  cluster=out/'cluster_config.sh';cluster.write_text('export ENV_FILE=/dev/null\nexport DATASET_DIR=/workspace/humanlm-cache/data\nexport MODEL_PATH='+cfg['initial_model_local']+'\nexport CACHE_DIR=/workspace/humanlm-cache/verl_cache\nexport OUTPUT_DIR='+str(out)+'\n');env['CLUSTER_CONFIG']=str(cluster)
  write_json(out/'config.json',cfg);write_json(out/'parent_lineage.json',{'parent_checkpoint':cfg['parent_checkpoint'],'parent_source':cfg['parent_source_sha256'],'read_only_parent':True,'new_clock_authorized':auth['new_stage_window_hours']});write_json(out/'resolved_config.json',resolve(cfg,resume));write_json(out/'resolved_continuation.json',resolve(cfg,resume));write_json(out/'runpod_identity.json',{'config_sha256':digest(cfg),'source_sha256':cfg['parent_source_sha256'],'world_size':8,'parent_run_id':cfg['parent_run_id']})
  (out/'STOP_AFTER_STEP').unlink(missing_ok=True)
  completed=threading.Event()
  def guard():
   while not completed.wait(15):
    total=costs(cfg);stage=total-clock['prior_total_upper_usd'];write_json(out/'cost_monitor.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'total_upper_usd':total,'stage_upper_usd':stage})
    if total>=cfg['cumulative_budget_cap_usd']-10 or stage>=cfg['stage_budget_cap_usd']-10 or time.time()>deadline-3700:(out/'STOP_AFTER_STEP').touch()
  thread=threading.Thread(target=guard,daemon=True);thread.start()
  with (out/'gpu_samples.csv').open('a') as gpu,(out/'console.log').open('a') as log:
   monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit','--format=csv,noheader,nounits','--loop=5'],stdout=gpu,stderr=log)
   try:
    proc=subprocess.Popen(argv(cfg,resume),cwd=ROOT/cfg['runtime_overlay'],env=env,stdout=log,stderr=subprocess.STDOUT);write_json(out/'trainer_pid.json',{'pid':proc.pid,'started_unix':time.time()});code=proc.wait()
   finally:completed.set();monitor.terminate();monitor.wait(timeout=10)
  write_json(out/'training_exit.json',{'returncode':code,'latest_checkpoint':(out/'latest_checkpointed_iteration.txt').read_text() if (out/'latest_checkpointed_iteration.txt').exists() else None,'cumulative_upper_usd':costs(cfg)});assert code==0,'Preserve rolling checkpoint; inspect console before resuming'
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');ap.add_argument('--resume-step',type=int);a=ap.parse_args();cfg=read_json(CONFIG)
 if a.execute:execute(cfg,a.resume_step)
 else:prepare(cfg)
