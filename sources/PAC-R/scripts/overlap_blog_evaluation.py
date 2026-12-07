"""Generate six authorized Blog panels on one separate GPU; score on leased CPU.
No trainer signals, no Pod administration, no additional evaluation examples.
"""
import fcntl,json,os,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.io import read_json,write_json
from humanlm_project.credentials import project_environment
cfg=read_json(ROOT/'configs/runpod/opinion_joint.json');base=ROOT/cfg['preflight_dir'];run=Path('/workspace/humanlm-cache/runs')/cfg['run_id']
env=project_environment(ROOT,required=('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET'))
env.update(PATH='/workspace/humanlm-env/bin:'+env.get('PATH',''),PYTHONPATH=str(ROOT/'src')+':'+str(ROOT),HUMANLM_SCIENTIFIC_CONFIG=str(ROOT/'configs/runpod/opinion_joint.json'))
def event(phase,**extra):
    d={'utc':datetime.now(timezone.utc).isoformat(),'phase':phase,**extra};write_json(base/'overlap_evaluation.json',d);print(json.dumps(d),flush=True)
def gate():
    deadline=datetime.fromisoformat(read_json(base/'execution_clock.json')['first_authorized_execution_utc']).timestamp()+86400
    def committed(p):return sum(x['actual_usd'] if x.get('actual_usd') is not None else x['reserved_usd'] for x in read_json(p).get('entries',[])) if p.exists() else 0
    lease=max(0,time.time()-datetime.fromisoformat('2026-11-28T19:20:00+00:00').timestamp())/3600*17.72
    upper=55+lease+committed(run/'api_budget.json')+committed(base/'evaluation_gpu_budget.json')+sum(committed(p) for p in (base/'evaluations').glob('*/api_budget.json'))
    if time.time()>deadline-120 or upper+12>450:raise RuntimeError('Shared budget/time gate closed; training left intact')
def cli(target,mode):return [sys.executable,'scripts/run_joint_evaluation.py','--config','configs/runpod/opinion_joint.json','--compute-backend','runpod','--target',target,'--execute','--judge-backend','anthropic','--'+mode]
def execute(command,logname):
    with (base/logname).open('a') as log:
        result=subprocess.run(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        event('stage_failed',log=logname,exit_code=result.returncode,training_left_running=True)
        raise RuntimeError('Evaluation stage failed; inspect '+logname+'; training left running, no automatic paid retry')
with (base/'overlap_evaluation.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for step in cfg['blog_evaluation_steps']:
        target=f'checkpoint_{step}';proof=run/f'export_verification_step_{step}.json'
        event('waiting_for_verified_export',target=target)
        while not (proof.exists() and read_json(proof).get('status')=='passed'):
            gate();time.sleep(20)
        gate();execute(cli(target,'prepare-only'),target+'_prepare_overlap.log')
        out=base/'evaluations'/target;result=out/'remote_generation_result.json'
        if not (result.exists() and read_json(result).get('records')==500):
            event('separate_gpu_generation',target=target)
            execute([sys.executable,'-m','modal','run','--detach','infra/modal_runpod_evaluation.py','--target',target],target+'_external_generation.log')
        gate();event('cpu_judging_while_training_continues',target=target)
        execute(cli(target,'score'),target+'_score_overlap.log')
        summary=read_json(out/'summary.anthropic.json')
        event('panel_complete',target=target,metrics=summary['metrics'])
    event('all_six_blog_panels_complete',paper_test='Still waits for full276; preselected175 unchanged')
