"""After the authorized276-step run, invoke existing export/evaluation CLIs. No Pod operations."""
import concurrent.futures,fcntl,json,os,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.io import read_json,write_json,append_jsonl
from humanlm_project.runpod_runtime import settings
cfg,platform,_=settings();run=Path(platform['physical_cache'])/'runs'/cfg['run_id'];base=ROOT/cfg['preflight_dir'];base.mkdir(parents=True,exist_ok=True)
clock=read_json(base/'execution_clock.json');deadline=datetime.fromisoformat(clock['first_authorized_execution_utc']).timestamp()+86400
# Conservative estimates, not an authoritativeRunPodinvoice. Includes initialdiagnostics and retainedstorage reserve.
lease_start=datetime.fromisoformat('2026-11-28T19:20:00+00:00').timestamp();hourly=17.52+.20
log=base/'continuation_events.jsonl'
def committed(path):
    if not path.exists():return 0
    return sum(x['actual_usd'] if x.get('actual_usd') is not None else x['reserved_usd'] for x in read_json(path).get('entries',[]))
def total_upper():
    return 20+35+max(0,time.time()-lease_start)/3600*hourly+committed(run/'api_budget.json')+committed(base/'evaluation_gpu_budget.json')+sum(committed(p) for p in (base/'evaluations').glob('*/api_budget.json'))
def event(kind,**extra):
    value={'utc':datetime.now(timezone.utc).isoformat(),'event':kind,'estimated_total_upper_usd':round(total_upper(),3),**extra};append_jsonl(log,value);print(json.dumps(value),flush=True)
def gate(extra=0):
    if time.time()>deadline-120 or total_upper()+extra>450:
        if (run/'trainer_pid.json').exists():(run/'STOP_AFTER_STEP').touch()
        raise RuntimeError('Sharedbudget/timegateclosed;stepboundarystoprequestediftrainingactive;Podmanagementunchanged')
def evaluate(target,mode):
    gate((60 if target=='paper_test' else 10) if mode=='score' else (2 if target=='paper_test' else .5)*hourly)
    command=[sys.executable,'scripts/run_joint_evaluation.py','--config','configs/runpod/opinion_joint.json','--compute-backend','runpod','--target',target,'--execute','--'+mode]
    if mode=='score':command+=['--judge-backend','anthropic']
    event('evaluation_started',target=target,mode=mode)
    with (base/(target+'_'+mode+'.log')).open('a') as output:code=subprocess.call(command,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT)
    if code:raise RuntimeError(f'{target}/{mode}failed;inspectprivatejoblogandretainedledgerbeforeanyretry')
    event('evaluation_finished',target=target,mode=mode)
with (base/'continuation.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    event('waiting_for_complete_training')
    while True:
        gate()
        marker=run/'latest_checkpointed_iteration.txt';text=marker.read_text().strip() if marker.exists() else '';step=int(text) if text.isdigit() else 0
        if step>=276 and not (run/'trainer_pid.json').exists():break
        time.sleep(30)
    event('training276_checkpoint_present')
    targets=[*[f'checkpoint_{n}' for n in cfg['comparison_steps']],'paper_test']
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as cpu:
        futures=[]
        for target in targets:
            step=175 if target=='paper_test' else int(target.rsplit('_',1)[1])
            proof=run/f'export_verification_step_{step}.json';until=time.time()+900
            while not (proof.exists() and read_json(proof).get('status')=='passed'):
                gate()
                if time.time()>until:raise RuntimeError('Verifiedexportmissing;do not skip or silently changecheckpoint')
                time.sleep(10)
            out=base/'evaluations'/target;result=out/'remote_generation_result.json';expected=3364 if target=='paper_test' else 500
            if not (result.exists() and read_json(result).get('records')==expected):evaluate(target,'generate')
            # One CPUjudgejob and oneGPUgenerationjob may overlap on the samelease.
            futures.append(cpu.submit(evaluate,target,'score'))
            for job in futures:
                if job.done():job.result()
        for job in futures:job.result()
    summaries=[]
    for target in targets:
        summary=read_json(base/'evaluations'/target/'summary.anthropic.json')
        summaries.append({'target':target,'summary':summary})
    write_json(base/'all_evaluation_results.json',summaries)
    event('all_authorized_evaluations_finished',results=str(base/'all_evaluation_results.json'),note='Coverage/officialcomparison/figuresstillrequireanalysis;thisisnotanautomaticreproductionpassclaim')
