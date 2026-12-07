"""Continue C's saved full state under the approved14:00 deadline; no optimizer reset."""
import os,sys,time,pathlib,json,socket,fcntl,subprocess,psutil
C=pathlib.Path('/workspace/jcn-control');P=pathlib.Path('/workspace/cs329h-research-cn-20261203');os.environ['HUMANLM_RESEARCH_PROJECT']=str(P);sys.path.insert(0,str(C))
from jcn_common import setup
setup();os.chdir(P)
from humanlm_project.io import read_json,write_json
from humanlm_project.research_execution import authorize,reserve_stage_fixed_costs,clean_runtime_environment,source_fingerprint,_train_in_owned_ray,stop_owned_tree
from humanlm_project.credentials import project_environment
run=pathlib.Path('/workspace/humanlm-cache/research/runs/rq2-c-ossm-cont150-v1');state=C/'C150-deadline-handoff.json'
def status(phase,**kw):write_json(state,{'phase':phase,'unix_time':time.time(),**kw})
a=read_json(C/'stage.json')
if a['deadline_unix']<=1796321051.5503833:raise RuntimeError('No approved deadline extension')
status('requesting_save_and_stop_at_completed_step');(run/'STOP_AFTER_STEP').touch()
while psutil.pid_exists(380623):
    if time.time()>a['deadline_unix']:raise RuntimeError('Extended deadline reached before prior leg exited')
    time.sleep(2)
receipt=read_json(run/'latest_recovery_receipt.json');step=receipt['step']
if step>=150:status('already_complete',step=step);raise SystemExit(0)
config=read_json(run/'config.json');bindings=read_json(run/'bindings.json');spec=read_json(run/'launch.json');identity=read_json(run/'research_run_identity.json');cp=run/f'global_step_{step}'
if receipt['world_size']!=4 or receipt['science_sha256']!=identity['science_sha256'] or receipt['runtime_sha256']!=source_fingerprint(P,pathlib.Path(bindings['runtime_root'])):raise RuntimeError('Actual saved source/science/world changed')
if not (cp/'data.pt').exists():raise RuntimeError('Native full-state checkpoint missing')
a=read_json(C/'stage.json');authorize(a,action='train/'+config['run_id'],identity=spec['authorization_identity']);reserve_stage_fixed_costs(a)
spec['argv']+=['trainer.resume_mode=resume_path','trainer.resume_from_path='+str(cp)]
write_json(run/f'launch_resume_{step}.json',spec);prior=read_json(run/'active_invocation.json');write_json(run/f'prior_invocation_before_resume_{step}.json',prior)
env=clean_runtime_environment(project_environment(P,required=('OPENROUTER_API_KEY',)));env.update(spec['environment_template']);env.update(PATH=str(pathlib.Path(sys.executable).parent)+':'+env['PATH'],HUMANLM_API_LEDGER=a['ledger_path'],HUMANLM_GLOBAL_API_CAP=str(a['total_cap_usd']),HUMANLM_GLOBAL_API_MAX_REQUESTS=str(a['max_api_requests']),HUMANLM_API_CAP=str(a['total_cap_usd']),HUMANLM_API_MAX_REQUESTS=str(a['max_api_requests']),HUMANLM_API_RATE_STATE=a['rate_state_path'],HUMANLM_EVALUATION_DEADLINE_UNIX=str(a['deadline_unix']),HUMANLM_EVALUATION_RPM=str(a['evaluation_rpm']),HUMANLM_API_MIN_INTERVAL_SECONDS=str(a.get('api_min_interval_seconds',0)),HUMANLM_EXECUTION_DEADLINE=str(time.monotonic()+a['deadline_unix']-time.time()),HUMANLM_RESUME_FROM=str(cp),HUMANLM_SAVE_RESERVE_SECONDS='220',HUMANLM_VALIDATION_RESERVE_SECONDS='0',HUMANLM_STEP_ESTIMATE_SECONDS='120',WANDB_MODE='online',WANDB_INIT_TIMEOUT='20',WANDB_RUN_GROUP='rq2-c-ossm-v1')
(run/'STOP_AFTER_STEP').unlink(missing_ok=True);write_json(run/'active_invocation.json',{'config':config,'bindings':bindings,'resume':str(cp),'started_unix':time.time(),'stage_id':a['stage_id']})
m=read_json(C/'processes.json');m['C150'].update(pid=os.getpid(),resume_from_step=step,resume_started_unix=time.time());write_json(C/'processes.json',m)
locks=[]
for gpu in [4,5,6,7]:
    f=(pathlib.Path(config['resources']['storage_root'])/'shared/locks'/f'gpu-{gpu}.lock').open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
with socket.socket() as check:check.bind(('127.0.0.1',17379))
log=(run/'ray_launcher.log').open('a');ray=subprocess.Popen([*spec['ray_start_argv'],'--block'],env=env,cwd=spec['cwd'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
try:
    ready=False
    for _ in range(60):
        if ray.poll() is not None:break
        try:
            with socket.create_connection(('127.0.0.1',17379),timeout=.2):ready=True;break
        except OSError:time.sleep(1)
    if not ready:raise RuntimeError('Owned resumed C Ray cluster not ready')
    alog=(C/'C150-resumed-byok.log').open('a');subprocess.Popen([sys.executable,str(C/'ensure_byok_reward_actors.py'),'17379'],stdout=alog,stderr=subprocess.STDOUT,start_new_session=True)
    status('restoring_complete_checkpoint_under_extended_deadline',step=step,pid=os.getpid(),deadline_unix=a['deadline_unix']);result=_train_in_owned_ray(spec,config,a,env,run,identity,str(cp));status('complete',receipt=result)
except BaseException as exc:status('failed_saved_state_preserved',error_type=type(exc).__name__);raise
finally:stop_owned_tree(ray);log.close()