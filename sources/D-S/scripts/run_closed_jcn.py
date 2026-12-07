"""Closed J/C/N launcher; real training, checks during steps; no upfront API probes."""
import os,sys,json,time,pathlib,fcntl,socket,subprocess,traceback,copy
P=pathlib.Path('/workspace/cs329h-research-closed-dpsync-20261203');C=pathlib.Path('/workspace/jcn-closed-control')
sys.path[:0]=[str(P/'src'),str(P/'runtime'),str(P/'runtime/recipe')]
os.environ['HUMANLM_COMPUTE_BACKEND']='runpod'
from humanlm_project.io import read_json,write_json,digest
from humanlm_project.credentials import project_environment
from humanlm_project.research_runtime import compile_launch,resolve_launch
from humanlm_project.research_execution import clean_runtime_environment,source_fingerprint,_train_in_owned_ray,stop_owned_tree,authorize
label=sys.argv[1];stop=int(sys.argv[2]) if len(sys.argv)>2 else None;resume_step=int(sys.argv[3]) if len(sys.argv)>3 else None
cfg=read_json(C/(label+'.json'));bindings=read_json(C/(label+'.bindings.json'));a=read_json(C/'stage.json')
if stop is not None:cfg['execution']['stop_step']=stop
run=pathlib.Path(cfg['resources']['storage_root'])/'runs'/cfg['run_id'];run.mkdir(parents=True,exist_ok=True)
cp=str(run/('global_step_'+str(resume_step))) if resume_step else None
spec=compile_launch(cfg,bindings,resume=cp)
spec['argv']+=['trainer.test_freq=-1','trainer.val_before_train=False','trainer.total_epochs=2' if cfg['science']['horizon']==150 else 'trainer.total_epochs=1','trainer.save_freq=25','trainer.max_actor_ckpt_to_keep=1','++trainer.checkpoint_steps=[5,10,15,20]']
authorize(a,action='train/'+cfg['run_id'],identity=spec['authorization_identity'])
identity={'science_sha256':spec['science_sha256'],'runtime_sha256':source_fingerprint(P,P/'runtime'),'world_size':len(cfg['resources']['gpu_ids'])}
if (run/'research_run_identity.json').exists():
 if not cp:raise RuntimeError('Existing run requires explicit resume')
 previous_identity=read_json(run/'research_run_identity.json');receipt=read_json(run/'latest_recovery_receipt.json')
 if previous_identity!=identity:
  migration=read_json(C/'J-runtime-handoff.json')
  if label!='J-fix' or migration['from_identity']!=previous_identity or migration['to_identity']!=identity or migration['step']!=resume_step:raise RuntimeError('Unrecorded runtime change')
  if previous_identity['science_sha256']!=identity['science_sha256'] or previous_identity['world_size']!=identity['world_size']:raise RuntimeError('Science/world changed during runtime-only fix')
  write_json(run/'pre_dp_sync_run_identity.json',previous_identity)
  write_json(run/'pre_dp_sync_checkpoint_receipt.json',receipt)
  write_json(run/'runtime_handoff_dp_sync.json',migration)
  write_json(run/'research_run_identity.json',identity)
 if receipt['step']!=resume_step or receipt['science_sha256']!=identity['science_sha256'] or receipt['runtime_sha256']!=previous_identity['runtime_sha256'] or not (pathlib.Path(cp)/'data.pt').exists():raise RuntimeError('Complete same-run source checkpoint required')
else:
 if cp:raise RuntimeError('Cannot restore without run identity')
 write_json(run/'research_run_identity.json',identity)
if (run/'active_invocation.json').exists():write_json(run/('invocation_before_resume_'+str(resume_step)+'.json'),read_json(run/'active_invocation.json'))
for name,value in [('config',cfg),('bindings',bindings),('launch',spec)]:write_json(run/(name+'.json'),value)
write_json(run/'active_invocation.json',{'config':cfg,'bindings':bindings,'resume':cp,'started_unix':time.time(),'stage_id':a['stage_id']})
(run/'cluster_config.sh').write_text(spec['cluster_config_contents']);(run/'STOP_AFTER_STEP').unlink(missing_ok=True)
env=clean_runtime_environment(project_environment(P,required=('OPENROUTER_API_KEY',)))
env.update(spec['environment_template']);env.update(PATH=str(pathlib.Path(sys.executable).parent)+':'+env['PATH'],HUMANLM_API_LEDGER=a['ledger_path'],HUMANLM_GLOBAL_API_CAP=str(a['total_cap_usd']),HUMANLM_GLOBAL_API_MAX_REQUESTS=str(a['max_api_requests']),HUMANLM_API_CAP=str(a['total_cap_usd']),HUMANLM_API_MAX_REQUESTS=str(a['max_api_requests']),HUMANLM_API_RATE_STATE=a['rate_state_path'],HUMANLM_EVALUATION_DEADLINE_UNIX=str(a['deadline_unix']),HUMANLM_EXECUTION_DEADLINE=str(time.monotonic()+a['deadline_unix']-time.time()),HUMANLM_SAVE_RESERVE_SECONDS='220',HUMANLM_VALIDATION_RESERVE_SECONDS='0',HUMANLM_STEP_ESTIMATE_SECONDS='120',HUMANLM_RESUME_FROM=cp or '',WANDB_MODE='online',WANDB_INIT_TIMEOUT='20',WANDB_RUN_GROUP='closed-jcn-20261203')
if resume_step is not None:env['WANDB_RUN_ID']=cfg['run_id']+'-budget-resume'+str(resume_step)
locks=[]
for gpu in cfg['resources']['gpu_ids']:
 f=(pathlib.Path(cfg['resources']['storage_root'])/'shared/locks'/('gpu-'+str(gpu)+'.lock')).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
with (run/'trainer.writer.lock').open('a') as writer:
 fcntl.flock(writer,fcntl.LOCK_EX|fcntl.LOCK_NB)
 port=int(env['RAY_ADDRESS'].rsplit(':',1)[1])
 with socket.socket() as probe:probe.bind(('127.0.0.1',port))
 log=(run/'ray_launcher.log').open('a')
 ray=subprocess.Popen([*spec['ray_start_argv'],'--block'],env=env,cwd=spec['cwd'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 state=C/(label+'-state.json')
 try:
  ready=False
  for _ in range(60):
   if ray.poll() is not None:break
   try:
    with socket.create_connection(('127.0.0.1',port),timeout=.2):ready=True;break
   except OSError:time.sleep(1)
  if not ready:raise RuntimeError('Owned Ray cluster failed to start')
  write_json(state,{'phase':'training_launched','pid':os.getpid(),'run_id':cfg['run_id'],'stop_step':cfg['execution']['stop_step'],'resume_from':resume_step,'unix_time':time.time()})
  result=_train_in_owned_ray(spec,cfg,a,env,run,identity,cp)
  write_json(state,{'phase':'prefix_completed','step':result['step'],'run_id':cfg['run_id'],'unix_time':time.time()})
 except BaseException as exc:
  write_json(state,{'phase':'failed','error_type':type(exc).__name__,'error':str(exc)[:300],'unix_time':time.time()});raise
 finally:stop_owned_tree(ray);log.close()
