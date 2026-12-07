"""D response endpoints: conditioned R/S and separate native learner-D diagnostics."""
import argparse,fcntl,json,os,sys,time,subprocess,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def main():
 p=argparse.ArgumentParser();p.add_argument('--control',default='/workspace/d-response-native-control-20261204');a=p.parse_args()
 C=Path(a.control);A=json.loads((C/'bundle/assets.json').read_text());P=Path(A['project_root']);D=Path(A['storage_root'])
 os.environ.update(HUMANLM_RESEARCH_PROJECT=str(P),HUMANLM_RESEARCH_CONTROL=str(C),HUMANLM_RESEARCH_DATA=str(D))
 sys.path[:0]=[str(C),str(P/'scripts'),str(P/'src')]
 from jcn_common import setup,prepare_eval,generate
 setup()
 from humanlm_project.io import read_json,write_json,read_jsonl,digest
 from humanlm_project.protocol import STATES
 from humanlm_project.conditioning_prompt import identity
 from humanlm_project.research_evaluation import reusable_generations
 from humanlm_project.research_scoring import score_jobs
 from humanlm_project.judge_profile import frozen_judges
 from checkpoint_export_protection import pin_checkpoint,protected_export
 lock=(C/'evaluation-watch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 cfg=read_json(C/'D-response.json');run=D/'runs'/cfg['run_id'];steps=[0,25,75,125,175,200]
 state={'panels':{},'steps':steps,'heartbeat':time.time(),'metric_definition':{'R_S':'conditioned on frozen D200 predictions','D':'learner native direct-state diagnostic; frozen predictor D is retained separately'}}
 mutex=threading.RLock()
 def event(label,phase,**kw):
  with mutex:
   state['panels'][label]={'phase':phase,'unix_time':time.time(),**kw};state['heartbeat']=time.time();write_json(C/'evaluation-watch.json',state)
   print(label,phase,flush=True)
 def export_step(step):
  cfg=read_json(C/'D-response.json');binding=read_json(C/'D-response.bindings.json')
  if not step:return read_json(C/'Q.model_receipt.json')
  proof=run/f'export_verification_step_{step}.json'
  return read_json(proof) if proof.exists() else protected_export(cfg,binding,read_json(C/'stage.json'),step,run/f'export_step_{step}')
 def component(step,part,receipt):
  label=f'Dresp{step}{part}';model=read_json(Path(A['base_eval'])/'manifest.json')['model'] if step==0 and part=='D' else receipt['model']
  cache={'cache_file':A['validation_cache_file'],'expected_cache':A['expected_validation_cache'],'conditioning_prompt':identity()} if part=='R' else None
  out=prepare_eval(label,model,['response'] if part=='R' else list(STATES),cache=cache,eligibility=C/'requested-panel500.json' if part=='R' else None)
  if step==0 and part=='D':
   source=Path(A['base_eval'])
   gg=reusable_generations(read_jsonl(out/'generation_requests.jsonl'),read_jsonl(source/'generations.jsonl'))
   if len(gg)!=3000:raise ValueError('J0 direct-state reuse request identity differs; do not buy replacements')
   expected={r['score_key'] for r in score_jobs(read_json(out/'manifest.json'),read_jsonl(out/'generation_requests.jsonl'),gg,read_json(out/'samples.json'),frozen_judges(P)['evaluation'])}
   rr=[r for r in read_jsonl(source/'scores.jsonl') if r['score_key'] in expected]
   if {r['score_key'] for r in rr}!=expected:raise ValueError('J0 direct-state scores not exactly reusable')
   (out/'generations.jsonl').write_text(''.join(json.dumps(g)+'\n' for g in gg))
   (out/'verified_reused_scores.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rr))
   write_json(out/'reuse-proof.json',{'source':str(source),'generation_count':3000,'score_count':len(rr),'new_calls':0})
  event(label,'generating_or_verified_cache')
  generate(out,receipt)
  with (C/(label+'-scoring.log')).open('a') as log:
   proc=subprocess.Popen([sys.executable,str(C/'jcn_common.py'),'score',str(out)],cwd=P,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,env=os.environ.copy())
  return out,proc
 exported=set();exporting={};generating={};scorers={};finished=set()
 with ThreadPoolExecutor(max_workers=2) as ep,ThreadPoolExecutor(max_workers=4) as gp:
  while time.time()<read_json(C/'stage.json')['deadline_unix']:
   cfg=read_json(C/'D-response.json')
   for step in steps:
    if step in exported or step in exporting:continue
    latest=run/'latest_checkpointed_iteration.txt';committed=int(latest.read_text()) if latest.exists() else 0
    if step and committed<step:continue
    if step:pin_checkpoint(cfg,step,skip_if_exported=True)
    event('Dresp'+str(step),'protecting_export')
    exporting[step]=ep.submit(export_step,step)
   for step,f in list(exporting.items()):
    if not f.done():continue
    try:
     receipt=f.result()
     for part in ['R','D']:
      label=f'Dresp{step}{part}';out=D/'evaluations'/label
      if (out/'summary.json').exists():finished.add((step,part));event(label,'complete_cached');continue
      generating[(step,part)]=gp.submit(component,step,part,receipt)
     exported.add(step)
    except BaseException as exc:
     event('Dresp'+str(step),'failed_preserved',error=type(exc).__name__+': '+str(exc)[:220]);raise
    del exporting[step]
   for key,f in list(generating.items()):
    if not f.done():continue
    step,part=key
    try:
     out,proc=f.result();scorers[key]=(out,proc);event(f'Dresp{step}{part}','scoring_running',pid=proc.pid)
    except BaseException as exc:event(f'Dresp{step}{part}','failed_preserved',error=type(exc).__name__+': '+str(exc)[:220]);raise
    del generating[key]
   for key,(out,proc) in list(scorers.items()):
    if proc.poll() is None:continue
    step,part=key
    if proc.returncode or not (out/'summary.json').exists():event(f'Dresp{step}{part}','scoring_failed_preserved',returncode=proc.returncode);raise RuntimeError('Endpoint score failed')
    finished.add(key);event(f'Dresp{step}{part}','complete')
    del scorers[key]
   with mutex:state['heartbeat']=time.time();write_json(C/'evaluation-watch.json',state)
   if len(finished)==len(steps)*2:break
   time.sleep(5)
if __name__=='__main__':main()
