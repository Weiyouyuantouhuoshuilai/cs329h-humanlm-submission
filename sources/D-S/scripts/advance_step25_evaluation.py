"""Advance the already authorized step25 panel at a safe training boundary.
Only stops/resumes the trainer; never manages the Pod. Judge runs after resume.
"""
import fcntl,json,os,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.io import read_json,write_json
from humanlm_project.runpod_runtime import settings
cfg,platform,_=settings()
run=Path(platform['physical_cache'])/'runs'/cfg['run_id']
base=ROOT/cfg['preflight_dir']
state=base/'early_step25_evaluation.json'
def event(phase,**extra):
    d={'utc':datetime.now(timezone.utc).isoformat(),'phase':phase,**extra}
    write_json(state,d);print(json.dumps(d),flush=True)
def gate():
    clock=read_json(base/'execution_clock.json')
    deadline=datetime.fromisoformat(clock['first_authorized_execution_utc']).timestamp()+86400
    def committed(p):
        return sum(e['actual_usd'] if e.get('actual_usd') is not None else e['reserved_usd'] for e in read_json(p).get('entries',[])) if p.exists() else 0
    lease=(time.time()-datetime.fromisoformat('2026-11-28T19:20:00+00:00').timestamp())/3600*17.72
    cost=55+max(0,lease)+committed(run/'api_budget.json')+sum(committed(p) for p in (base/'evaluations').glob('*/api_budget.json'))
    if time.time()>deadline-120 or cost+20>450:raise RuntimeError('Shared time/budget gate closed')
def last_step():
    p=run/'train_metrics.jsonl'
    return json.loads(p.read_text().splitlines()[-1])['global_step'] if p.exists() else 0
def command(mode):
    x=[sys.executable,'scripts/run_joint_evaluation.py','--config','configs/runpod/opinion_joint.json','--compute-backend','runpod','--target','checkpoint_25','--execute','--'+mode]
    return x+(['--judge-backend','anthropic'] if mode=='score' else [])
def launch(cmd,name):
    output=(base/name).open('a')
    return subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
with (base/'early_step25_evaluation.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    event('waiting_for_safe_boundary',trigger_after_step=49)
    while last_step()<49:
        gate()
        if not (run/'trainer_pid.json').exists():raise RuntimeError('Trainer ended before requested boundary; inspect before resuming')
        time.sleep(15)
    gate()
    if last_step()>=276:raise RuntimeError('Training already complete; leave evaluations to final controller')
    (run/'STOP_AFTER_STEP').touch()
    event('requested_checkpoint_and_trainer_exit',observed_step=last_step())
    until=time.time()+900
    while (run/'trainer_pid.json').exists():
        if time.time()>until:raise RuntimeError('Trainer exit timeout; do not kill or launch competing generation')
        time.sleep(5)
    checkpoint=int((run/'latest_checkpointed_iteration.txt').read_text().strip())
    if checkpoint<49:raise RuntimeError('Safe boundary checkpoint missing')
    until=time.time()+180
    while True:
        used=[int(x.strip()) for x in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()]
        if max(used)<2000:break
        if time.time()>until:raise RuntimeError('GPU memory still occupied; do not kill other processes')
        time.sleep(5)
    gate();event('generating_existing_step25_panel',resume_checkpoint=checkpoint)
    code=launch(command('generate'),'early_step25_generate.log').wait()
    gate()
    trainer=launch([sys.executable,'scripts/runpod.py','train','--resume-step',str(checkpoint),'--stop-step','276'],'early_resume_training.log')
    event('training_resume_launched',resume_checkpoint=checkpoint,trainer_pid=trainer.pid,generation_exit_code=code)
    until=time.time()+900
    while last_step()<=checkpoint:
        if trainer.poll() is not None:raise RuntimeError('Resume process exited; inspect early_resume_training.log')
        if time.time()>until:raise RuntimeError('Resume first-update timeout; trainer left intact')
        time.sleep(10)
    if code:raise RuntimeError('Generation failed; training resumed; inspect retained generation log before retry')
    gate();scorer=launch(command('score'),'early_step25_score.log')
    event('training_resumed_scoring_in_parallel',resume_checkpoint=checkpoint,verified_step=last_step(),trainer_pid=trainer.pid,scorer_pid=scorer.pid)
    code=scorer.wait()
    event('score_finished' if code==0 else 'score_failed',exit_code=code,training_left_running=True)
    if code:raise RuntimeError('Scoring failed; preserve ledger and cached replies')
