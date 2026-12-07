"""Native C50 -> C150 continuation, authorized after the matched C50/N50 comparison."""
import os,sys,json,time,pathlib,copy,subprocess,socket,fcntl,traceback
C=pathlib.Path('/workspace/jcn-control');P=pathlib.Path('/workspace/cs329h-research-cn-20261203')
os.environ['HUMANLM_RESEARCH_PROJECT']=str(P);sys.path.insert(0,str(C))
from jcn_common import setup,update_auth
setup();os.chdir(P)
from humanlm_project.io import read_json,write_json,digest
from humanlm_project.research_runtime import compile_launch,resolve_launch
from humanlm_project.research_execution import clean_runtime_environment,source_fingerprint,reserve_stage_fixed_costs,authorize,_train_in_owned_ray,stop_owned_tree
from humanlm_project.credentials import project_environment
ROOT=pathlib.Path('/workspace/humanlm-cache/research');parent=ROOT/'runs/rq2-c-ossm-v1';cp=parent/'global_step_50'
old=read_json(parent/'active_invocation.json');base=copy.deepcopy(old['config']);bindings=old['bindings'];run='rq2-c-ossm-cont150-v1';base['run_id']=run
# Reuse the mature C recipe renderer, then explicitly record the authorized horizon extension.
# The prefix validator is frozen to horizon100, so it does not validate this continuation.
spec=compile_launch(base,bindings)
config=copy.deepcopy(base);config['science']['horizon']=150;config['execution']['stop_step']=150
spec['argv']+=['trainer.total_training_steps=150','trainer.total_epochs=2','trainer.resume_mode=resume_path','trainer.resume_from_path='+str(cp)]
spec['environment_template']['HUMANLM_EXECUTION_STOP']='150'
spec['science_sha256']=digest(config['science']);spec['config_sha256']=digest(config)
spec['authorization_identity']=digest({'run_id':run,'science':config['science'],'resources':config['resources']})
out=ROOT/'runs'/run;out.mkdir(parents=True,exist_ok=True)
if (out/'active_invocation.json').exists():raise RuntimeError('Continuation already launched; use its actual checkpoint, never restart blindly')
receipt=read_json(parent/'latest_recovery_receipt.json')
if receipt['step']!=50 or receipt['world_size']!=4 or not (cp/'data.pt').exists():raise RuntimeError('Complete C50 checkpoint required')
runtime_hash=source_fingerprint(P,pathlib.Path(bindings['runtime_root']))
if runtime_hash!=receipt['runtime_sha256']:raise RuntimeError('Native C source changed since checkpoint50')
resolved=resolve_launch(spec)
if resolved['trainer']['total_training_steps']!=150 or resolved['trainer']['total_epochs']!=2 or resolved['trainer']['resume_from_path']!=str(cp):raise RuntimeError('Native continuation resolution differs')
if resolved['actor_rollout_ref']['actor']['optim']['lr']!=1e-6:raise RuntimeError('LR changed')
write_json(out/'resolved_config.json',resolved);write_json(out/'continuation.json',{'parent_run':old['config']['run_id'],'checkpoint':str(cp),'parent_receipt':receipt,'horizon_change':[100,150],'epochs':2,'optimizer_scheduler_rng_dataloader':'native full checkpoint restore','reference_model':'unchanged H175','global_batch':32,'group_size':4,'mini_trajectories':16,'scheduler':'constant','warmup':0,'comparison_scope':'exploratory continuation; matched C50/N50 retained','source_unchanged':True,'prefix_validator_not_claimed':True})
write_json(out/'launch.json',spec);write_json(out/'config.json',config);write_json(out/'bindings.json',bindings)
def add(a):
 a['actions']['train/'+run]=spec['authorization_identity'];a['training_stop_ceiling_by_run'][run]=150;return a
a=update_auth(add);authorize(a,action='train/'+run,identity=spec['authorization_identity']);reserve_stage_fixed_costs(a)
env=clean_runtime_environment(project_environment(P,required=('OPENROUTER_API_KEY',)));env.update(spec['environment_template'])
env.update(PATH=str(pathlib.Path(sys.executable).parent)+':'+env['PATH'],HUMANLM_API_LEDGER=a['ledger_path'],HUMANLM_GLOBAL_API_CAP=str(a['total_cap_usd']),HUMANLM_GLOBAL_API_MAX_REQUESTS=str(a['max_api_requests']),HUMANLM_API_CAP=str(a['total_cap_usd']),HUMANLM_API_MAX_REQUESTS=str(a['max_api_requests']),HUMANLM_API_RATE_STATE=a['rate_state_path'],HUMANLM_EVALUATION_DEADLINE_UNIX=str(a['deadline_unix']),HUMANLM_EVALUATION_RPM=str(a['evaluation_rpm']),HUMANLM_API_MIN_INTERVAL_SECONDS=str(a.get('api_min_interval_seconds',0)),HUMANLM_EXECUTION_DEADLINE=str(time.monotonic()+a['deadline_unix']-time.time()),HUMANLM_RESUME_FROM=str(cp),HUMANLM_SAVE_RESERVE_SECONDS='220',HUMANLM_VALIDATION_RESERVE_SECONDS='0',HUMANLM_STEP_ESTIMATE_SECONDS='120',WANDB_MODE='online',WANDB_INIT_TIMEOUT='20',WANDB_RUN_GROUP=old['config']['run_id'])
identity={'science_sha256':spec['science_sha256'],'runtime_sha256':runtime_hash,'world_size':4}
write_json(out/'research_run_identity.json',identity);write_json(out/'active_invocation.json',{'config':config,'bindings':bindings,'resume':str(cp),'started_unix':time.time(),'stage_id':a['stage_id']})
(out/'cluster_config.sh').write_text(spec['cluster_config_contents'])
locks=[]
for gpu in bindings.get('gpu_ids',config['resources']['gpu_ids']):
 f=(ROOT/'shared/locks'/f'gpu-{gpu}.lock').open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
port=bindings['ray_ports']['head']
with socket.socket() as sock:sock.bind(('127.0.0.1',port))
state=C/'C150-state.json';write_json(state,{'phase':'starting_native_C50_to150','pid':os.getpid(),'run_id':run,'started_unix':time.time(),'original_deadline_unix':a['deadline_unix']})
log=(out/'ray_launcher.log').open('a');ray=subprocess.Popen([*spec['ray_start_argv'],'--block'],env=env,cwd=spec['cwd'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
try:
 ready=False
 for _ in range(60):
  if ray.poll() is not None:break
  try:
   with socket.create_connection(('127.0.0.1',port),timeout=.2):ready=True;break
  except OSError:time.sleep(1)
 if not ready:raise RuntimeError('Owned C continuation Ray cluster failed to start')
 result=_train_in_owned_ray(spec,config,a,env,out,identity,str(cp));write_json(state,{'phase':'training_complete','receipt':result,'finished_unix':time.time()})
except BaseException as exc:
 write_json(state,{'phase':'failed','error_type':type(exc).__name__,'failed_unix':time.time(),'run_id':run});raise
finally:stop_owned_tree(ray);log.close()