"""Explicit stage guard and durable run state; no action on module import."""
import fcntl,hashlib,json,math,os,re,subprocess,time,sys
from pathlib import Path
from .io import digest,read_json,write_json
from .budget import Ledger,BudgetExceeded

def authorize(auth,*,action,identity,now=None,read_only=False):
    now=time.time() if now is None else now
    if auth.get('schema')!=1 or auth.get('scope')!='humanlm-research-stage' or auth.get('approved') is not True:
        raise PermissionError('New explicit research-stage authorization required')
    allowed=auth.get('actions',{}).get(action)
    if allowed is None or identity not in (allowed if isinstance(allowed,list) else [allowed]):
        raise PermissionError('Action identity differs from authorized scope')
    for field in ('total_cap_usd','deadline_unix','max_api_requests'):
        if isinstance(auth.get(field),bool) or not isinstance(auth.get(field),(float,int)) or not math.isfinite(auth[field]):raise ValueError('Invalid authorization '+field)
    if type(auth['max_api_requests']) is not int:raise ValueError('Integer API request ceiling required')
    if auth['total_cap_usd']<=0 or auth['max_api_requests']<=0 or (not read_only and now>=auth['deadline_unix']):
        raise BudgetExceeded('Stage cap/deadline exhausted')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',auth.get('stage_id','')):raise ValueError('Unsafe stage ID')
    return auth

def authorize_evaluation(auth,manifest,*,kind='eval',read_only=False):
    action=kind+'/'+manifest['target'];identity=digest(manifest)
    if action in auth.get('actions',{}):return authorize(auth,action=action,identity=identity,read_only=read_only)
    from .research_evaluation import authorization_protocol_identity
    for name,policy in auth.get('evaluation_policies',{}).items():
        if kind not in policy.get('kinds',[]):continue
        if authorization_protocol_identity(manifest['protocol'])!=policy['protocol_identity']:continue
        model=manifest['model']
        if model.get('run_id')!=policy.get('run_id') or model.get('source_science_sha256')!=policy.get('science_sha256') or model.get('step') not in policy.get('steps',[]):continue
        # Authorize the parent policy itself; this is a derived checkpoint action.
        return authorize(auth,action='evaluation-policy/'+name,identity=digest(policy),read_only=read_only)
    raise PermissionError('Manifest does not match an authorized endpoint or frozen checkpoint policy')

def reserve_once(ledger,key,amount,kind):
    """Used for a single whole-Pod lease reservation shared by parallel jobs."""
    if not math.isfinite(amount) or amount<0:raise ValueError('Invalid reservation')
    def change(data):
        found=next((x for x in data['entries'] if x['key']==key),None)
        if found:
            if found['reserved_usd']!=amount or found['kind']!=kind:raise BudgetExceeded('Reservation identity changed')
            return False
        committed=sum(x['actual_usd'] if x.get('actual_usd') is not None else x['reserved_usd'] for x in data['entries'])
        if committed+amount+ledger.reserve>ledger.limit:raise BudgetExceeded('Stage budget exhausted')
        data['entries'].append({'key':key,'kind':kind,'reserved_usd':amount,'actual_usd':None,'time':time.time()})
        return True
    return ledger._locked(change)

def reserve_stage_fixed_costs(auth):
    # This stage may explicitly exclude an already rented Pod from the API/Modal cap.
    # Preserve the original all-in accounting unless that user-approved flag is set.
    if auth.get('pod_lease_excluded_from_cap') is True:
        storage=float(auth['storage_ceiling_usd'])
        if not math.isfinite(storage) or storage<0:raise ValueError('Invalid storage ceiling')
        ledger=Ledger(auth['ledger_path'],limit=auth['total_cap_usd'],reserve=0,strict_limit=True)
        reserve_once(ledger,'storage/'+auth['stage_id'],storage,'storage_transfer')
        return ledger
    rate=float(auth['lease_rate_usd_per_hour']);started=float(auth['lease_started_unix'])
    ceiling=float(auth['lease_ceiling_usd']);storage=float(auth['storage_ceiling_usd'])
    if any(not math.isfinite(x) for x in (rate,started,ceiling,storage)) or rate<=0 or started>time.time() or storage<0:
        raise ValueError('Explicit actual lease quote/start time and storage ceiling required')
    if rate*(auth['deadline_unix']-started)/3600>ceiling+1e-8:raise BudgetExceeded('Lease ceiling does not cover setup/idle through authorized deadline')
    ledger=Ledger(auth['ledger_path'],limit=auth['total_cap_usd'],reserve=0,strict_limit=True)
    reserve_once(ledger,'lease/'+auth['lease_id'],ceiling,'whole_pod_lease')
    reserve_once(ledger,'storage/'+auth['stage_id'],storage,'storage_transfer')
    return ledger

def checkpoint_receipt(path,*,world_size,science_sha256,runtime_sha256):
    from .checkpoint_retention import checkpoint_files
    path=Path(path).resolve();match=re.fullmatch(r'global_step_([1-9][0-9]*)',path.name)
    if not match:raise ValueError('Not a committed checkpoint directory')
    required=checkpoint_files(path,world_size)
    if any(not p.is_file() or p.is_symlink() or p.stat().st_size==0 for p in required):raise ValueError('Incomplete native model/optimizer/extra/dataloader state')
    files={}
    for p in sorted(path.rglob('*')):
        if not p.is_file():continue
        if p.is_symlink() or not p.resolve().is_relative_to(path):raise ValueError('Unsafe checkpoint metadata path')
        with p.open('rb') as stream:h=hashlib.file_digest(stream,'sha256').hexdigest()
        files[str(p.relative_to(path))]={'bytes':p.stat().st_size,'sha256':h}
    return {'step':int(match[1]),'world_size':world_size,'science_sha256':science_sha256,'runtime_sha256':runtime_sha256,'files':files}

def verify_resume(path,receipt,*,world_size,science_sha256,runtime_sha256):
    actual=checkpoint_receipt(path,world_size=world_size,science_sha256=science_sha256,runtime_sha256=runtime_sha256)
    if actual!=receipt:raise ValueError('Checkpoint/science/runtime/world-size mismatch; no implicit migration')
    return actual

def pod_only(project):
    project=Path(project).resolve()
    if not project.is_relative_to('/workspace') or os.environ.get('HUMANLM_COMPUTE_BACKEND')!='runpod':
        raise RuntimeError('Execute only from the configured RunPod /workspace; local payload execution forbidden')
    return project


def source_fingerprint(project,runtime):
    project=Path(project);runtime=Path(runtime)
    files=list((project/'src/humanlm_project').rglob('*.py'))+list((project/'src/humanlm_project/assets').glob('*'))+list((project/'evaluation').glob('*.py'))+[project/'configs/training_judges.json']
    hashes={str(p.relative_to(project)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}
    return digest({'project':hashes,'overlay':read_json(runtime/'project_overlay.json')})

def clean_runtime_environment(environment):
    # Prevent a previous penalty/stop/ledger from contaminating a different run.
    blocked={'RAY_ADDRESS','CUDA_VISIBLE_DEVICES','WANDB_RUN_ID','WANDB_RESUME','WANDB_DIR'}
    return {k:v for k,v in environment.items() if not k.startswith('HUMANLM_') and k not in blocked}

def run_training(config,bindings,auth,asset_receipt,*,resume=None,resume_receipt=None):
    """Run an already preflighted job on Pod. Never changes the Pod itself."""
    from .research_runtime import compile_launch
    project=pod_only(bindings['project_root']);spec=compile_launch(config,bindings,resume=resume)
    from .judge_profile import profile_identity
    if config['science']['judges_sha256']!=profile_identity(project):raise ValueError('Judge configuration changed before training')
    authorize(auth,action='train/'+config['run_id'],identity=spec['authorization_identity'])
    if config['execution']['stop_step']>auth['training_stop_ceiling_by_run'].get(config['run_id'],0):raise PermissionError('Training execution stop exceeds authorized stage ceiling')
    if spec['missing_assets']:raise ValueError('Freeze and verify actual identity/data/cache assets before execution')
    if asset_receipt.get('science_sha256')!=spec['science_sha256'] or asset_receipt.get('resources_sha256')!=spec['resources_sha256'] or asset_receipt.get('bindings_sha256')!=spec['bindings_sha256'] or asset_receipt.get('status')!='passed':raise ValueError('Matching actual asset/preflight receipt required')
    if any(asset_receipt.get(k)!='passed' for k in ('native_imports','model_revision','identity_data','rendered_prompts','resolved_config')):raise ValueError('Unverified data/config prerequisites')
    integrated=asset_receipt.get('checks_during_training') is True
    if asset_receipt.get('gpu_nccl')!='passed' and not (integrated and asset_receipt.get('gpu_nccl')=='pending_first_training_step'):
        raise ValueError('GPU communication must be verified or explicitly checked in P0 training')
    for key in ('train_file','val_file'):
        path=Path(bindings[key]);expected=asset_receipt['data_files'][path.name]
        with path.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
        if actual!=expected['sha256'] or path.stat().st_size!=expected['bytes']:raise ValueError('Data changed after preflight')
    from .research_cloud import verify_model_export
    verify_model_export(bindings['model_path'],asset_receipt['model_receipt'])
    if asset_receipt.get('training_batches_per_epoch',0)<config['execution']['stop_step']:raise ValueError('Frozen dataset cannot reach requested prefix without changing epoch semantics')
    runtime=Path(spec['cwd']);overlay=read_json(runtime/'project_overlay.json')
    for relative,h in overlay['patched_sha256'].items():
        if hashlib.sha256((runtime/relative).read_bytes()).hexdigest()!=h:raise ValueError('Runtime overlay changed after build')
    runtime_sha=source_fingerprint(project,runtime)
    if asset_receipt.get('source_sha256')!=runtime_sha:raise ValueError('Source differs from actual preflight receipt')
    if resume:
        if resume_receipt is None:raise ValueError('Full-state resume receipt required')
        proof=verify_resume(resume,resume_receipt,world_size=len(config['resources']['gpu_ids']),science_sha256=spec['science_sha256'],runtime_sha256=runtime_sha)
        if proof['step']>=config['execution']['stop_step']:raise ValueError('Already at execution stop')
    from .credentials import project_environment
    env=clean_runtime_environment(project_environment(project,required=('OPENROUTER_API_KEY',)))
    env.update(spec['environment_template'])
    env['PATH']=str(Path(sys.executable).parent)+os.pathsep+env.get('PATH','')
    out=Path(env['HUMANLM_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    with (out/'trainer.writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity_file=out/'research_run_identity.json'
        identity={'science_sha256':spec['science_sha256'],'runtime_sha256':runtime_sha,'world_size':len(config['resources']['gpu_ids'])}
        if identity_file.exists():
            if read_json(identity_file)!=identity or resume is None:raise ValueError('Existing run requires explicit same-run resume')
        else:
            if resume:raise ValueError('Restore run identity before resuming on another Pod')
            write_json(identity_file,identity)
        shared=Path(config['resources']['storage_root'])/'shared';ledger_path=shared/(auth['stage_id']+'_total_budget.json')
        if str(ledger_path)!=auth['ledger_path']:raise ValueError('Training and other jobs must use the same authorized total ledger')
        ledger=reserve_stage_fixed_costs(auth)
        env.update(HUMANLM_API_LEDGER=str(ledger_path),HUMANLM_GLOBAL_API_CAP=str(auth['total_cap_usd']),HUMANLM_GLOBAL_API_MAX_REQUESTS=str(auth['max_api_requests']),
                   HUMANLM_API_CAP=str(auth['total_cap_usd']),HUMANLM_API_MAX_REQUESTS=str(auth['max_api_requests']),
                   HUMANLM_EVALUATION_DEADLINE_UNIX=str(auth['deadline_unix']),HUMANLM_EVALUATION_RPM=str(auth.get('evaluation_rpm',240)),
                   HUMANLM_API_MIN_INTERVAL_SECONDS=str(auth.get('api_min_interval_seconds',0)),
                   HUMANLM_EXECUTION_DEADLINE=str(time.monotonic()+auth['deadline_unix']-time.time()),HUMANLM_RESUME_FROM=resume or '',
                   HUMANLM_SAVE_RESERVE_SECONDS='220',HUMANLM_VALIDATION_RESERVE_SECONDS='0',HUMANLM_STEP_ESTIMATE_SECONDS='120',
                   WANDB_MODE='online' if env.get('WANDB_API_KEY') else 'disabled',WANDB_INIT_TIMEOUT='20')
        (out/'cluster_config.sh').write_text(spec['cluster_config_contents'])
        write_json(out/'active_invocation.json',{'config':config,'bindings':bindings,'resume':resume,'started_unix':time.time(),'stage_id':auth['stage_id']})
        (out/'STOP_AFTER_STEP').unlink(missing_ok=True)
        import socket
        probe_port=int(env['RAY_ADDRESS'].rsplit(':',1)[1])
        with socket.socket() as check:
            try:check.bind(('127.0.0.1',probe_port))
            except OSError:raise RuntimeError('Ray head port already occupied; no implicit cluster attachment')
        # Start an isolated cluster; never run `ray stop` against unrelated sessions.
        ray_log=(out/'ray_launcher.log').open('a')
        ray_proc=subprocess.Popen([*spec['ray_start_argv'],'--block'],env=env,cwd=spec['cwd'],stdout=ray_log,stderr=subprocess.STDOUT,start_new_session=True)
        import socket
        port=int(env['RAY_ADDRESS'].rsplit(':',1)[1]);ready=False
        for _ in range(60):
            if ray_proc.poll() is not None:break
            try:
                with socket.create_connection(('127.0.0.1',port),timeout=.2):ready=True;break
            except OSError:time.sleep(1)
        if not ready:
            stop_owned_tree(ray_proc);ray_log.close();raise RuntimeError('Owned Ray cluster failed to start')
        try:
            return _train_in_owned_ray(spec,config,auth,env,out,identity,resume)
        finally:
            stop_owned_tree(ray_proc);ray_log.close()

def _train_in_owned_ray(spec,config,auth,env,out,identity,resume):
        with (out/'console.log').open('a') as log,(out/'gpu_samples.csv').open('a') as gpu:
            monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit','--format=csv,noheader,nounits','--loop=5'],stdout=gpu,stderr=log,env=env)
            try:
                proc=subprocess.Popen(spec['argv'],env=env,cwd=spec['cwd'],stdout=log,stderr=subprocess.STDOUT)
                write_json(out/'trainer_pid.json',{'pid':proc.pid})
                while proc.poll() is None:
                    if time.time()>auth['deadline_unix']-220:(out/'STOP_AFTER_STEP').touch()
                    if time.time()>auth['deadline_unix']:
                        proc.terminate()
                        try:proc.wait(timeout=30)
                        except subprocess.TimeoutExpired:proc.kill();proc.wait()
                        raise BudgetExceeded('Hard deadline; preserve last complete checkpoint')
                    time.sleep(2)
                if proc.returncode:raise RuntimeError('Trainer failed; inspect private Pod log')
            finally:
                monitor.terminate();monitor.wait(timeout=10)
        step=int((out/'latest_checkpointed_iteration.txt').read_text())
        receipt=checkpoint_receipt(out/f'global_step_{step}',world_size=identity['world_size'],science_sha256=identity['science_sha256'],runtime_sha256=identity['runtime_sha256'])
        write_json(out/'latest_recovery_receipt.json',receipt)
        return receipt


def stop_owned_tree(proc):
    """Terminate descendants of this invocation only; never use global ray stop."""
    import psutil,signal
    if proc.poll() is not None:return
    try:children=psutil.Process(proc.pid).children(recursive=True)
    except psutil.NoSuchProcess:children=[]
    try:
        if os.getpgid(proc.pid)!=proc.pid:raise RuntimeError('Refuse cleanup outside owned process group')
        os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError:pass
    for child in reversed(children):
        try:child.terminate()
        except psutil.NoSuchProcess:pass
    _,alive=psutil.wait_procs(children,timeout=10)
    for child in alive:
        try:child.kill()
        except psutil.NoSuchProcess:pass
    try:proc.wait(timeout=10)
    except subprocess.TimeoutExpired:proc.kill();proc.wait()
