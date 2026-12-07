"""E expert handoff; reuse existing protected export, Modal generation and scoring."""
import argparse,fcntl,json,os,subprocess,sys,time,threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--project',required=True);p.add_argument('--control',required=True);p.add_argument('--data',required=True)
 a=p.parse_args()
 project,control,data=map(lambda x:Path(x).resolve(),(a.project,a.control,a.data))
 if any(not x.is_relative_to('/workspace') for x in (project,control,data)):raise ValueError('Pod-only paths')
 os.environ.update(HUMANLM_RESEARCH_PROJECT=str(project),HUMANLM_RESEARCH_CONTROL=str(control),HUMANLM_RESEARCH_DATA=str(data))
 sys.path[:0]=[str(project/'scripts'),str(project/'src')]
 from jcn_common import setup,prepare_eval,generate,score
 setup()
 from humanlm_project.io import read_json,write_json
 from checkpoint_export_protection import pin_checkpoint,protected_export
 cfg=read_json(control/'config.json');bindings=read_json(control/'bindings.json')
 plan=read_json(control/'evaluation-plan.json');steps=plan['steps'];prefix=plan['label_prefix']
 os.environ['HUMANLM_LABEL_PREFIX']=prefix
 base=Path(cfg['resources']['storage_root'])/'runs'/cfg['run_id']
 lock=(control/'evaluation-watch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 state={'requested':{prefix:steps},'panels':{},'heartbeat':time.time()};mutex=threading.RLock()
 submitted=set();futures={};scorers={};analyses=[]
 def event(label,phase,**extra):
  with mutex:
   state['panels'][label]={'phase':phase,'unix_time':time.time(),**extra}
   state['heartbeat']=time.time();write_json(control/'evaluation-watch.json',state)
   print(label,phase,flush=True)
 def endpoint(step):
  label=prefix+str(step)
  if step==0 and plan.get('initial_reuse_directory'):
   from humanlm_project.rq3.core200 import verify_base
   proof=verify_base(plan['initial_reuse_directory'],cfg,
      data/'inputs/validation500/samples.json',project/'external/humanlm/humanlm')
   out=data/'evaluations'/label;out.parent.mkdir(parents=True,exist_ok=True)
   if not out.exists():out.symlink_to(Path(plan['initial_reuse_directory']).resolve(),target_is_directory=True)
   write_json(control/'base-reuse-proof.json',proof)
   event(label,'reused_verified_initial_endpoint',accepted=proof['score_count'])
   return out,None
  if step==0:receipt=read_json(control/'Q.model_receipt.json')
  else:
   proof=base/f'export_verification_step_{step}.json'
   event(label,'exporting_protected_checkpoint')
   receipt=read_json(proof) if proof.exists() else protected_export(cfg,bindings,read_json(control/'stage.json'),step,base/f'export_step_{step}')
  out=prepare_eval(label,{**receipt.get('model',{}),'path':str(base/f'export_step_{step}') } if step else {**cfg['science']['initial_model'],'path':bindings['model_path']},['response',*plan['states']])
  if step==0 and plan.get('initial_reuse_directory'):
   from humanlm_project.io import read_jsonl
   from humanlm_project.research_evaluation import reusable_generations
   source=Path(plan['initial_reuse_directory'])/'generations.jsonl'
   if source.exists():
    verified=reusable_generations(read_jsonl(out/'generation_requests.jsonl'),read_jsonl(source))
    if len(verified)==read_json(out/'manifest.json')['request_count']:
     (out/'generations.jsonl').write_text(''.join(json.dumps(g)+'\n' for g in verified))
     event(label,'reused_verified_initial_generations',count=len(verified))
  event(label,'Modal_generation_or_verified_reuse')
  generate(out,receipt)
  event(label,'Haiku_scoring')
  log=(control/(label+'-scoring.log')).open('a')
  proc=subprocess.Popen([sys.executable,str(project/'scripts/jcn_common.py'),'score',str(out)],cwd=project,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  log.close();return out,proc
 with ThreadPoolExecutor(max_workers=int(read_json(control/'stage.json').get('endpoint_workers',2))) as pool:
  while time.time()<read_json(control/'stage.json')['deadline_unix']:
   for step in steps:
    if step in submitted:continue
    label=prefix+str(step);out=data/'evaluations'/label
    if (out/'summary.json').exists():submitted.add(step);event(label,'complete_cached');continue
    latest=base/'latest_checkpointed_iteration.txt';committed=int(latest.read_text()) if latest.exists() else 0
    if step and committed<step:continue
    if step:
     proof=base/f'export_verification_step_{step}.json'
     if not proof.exists():
      try:pin_checkpoint(cfg,step,skip_if_exported=True)
      except Exception as exc:event(label,'checkpoint_pin_failed',error=type(exc).__name__+': '+str(exc)[:180]);raise
    submitted.add(step);futures[step]=pool.submit(endpoint,step)
   for step,future in list(futures.items()):
    if not future.done():continue
    label=prefix+str(step)
    try:
     out,proc=future.result()
     if proc is None:
      event(label,'complete_cached')
      alog=(control/'analysis.log').open('a')
      analyses.append(subprocess.Popen([sys.executable,str(project/'scripts/analyze_e_endpoints.py')],cwd=project,stdout=alog,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'HUMANLM_J_STEPS':json.dumps(steps)}))
      alog.close()
     else:scorers[step]=(out,proc);event(label,'scoring_running',pid=proc.pid)
    except BaseException as exc:event(label,'failed_preserved',error=type(exc).__name__+': '+str(exc)[:200])
    del futures[step]
   for step,(out,proc) in list(scorers.items()):
    if proc.poll() is None:continue
    complete=proc.returncode==0 and (out/'summary.json').exists()
    event(prefix+str(step),'complete' if complete else 'scoring_failed_preserved',returncode=proc.returncode)
    if complete:
     alog=(control/'analysis.log').open('a')
     analyses.append(subprocess.Popen([sys.executable,str(project/'scripts/analyze_e_endpoints.py')],cwd=project,stdout=alog,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'HUMANLM_J_STEPS':json.dumps(steps)}))
     alog.close()
    del scorers[step]
   with mutex:state['heartbeat']=time.time();write_json(control/'evaluation-watch.json',state)
   if len(submitted)==len(steps) and not futures and not scorers:break
   time.sleep(5)
 for proc in analyses:
  if proc.wait()!=0:raise RuntimeError('Offline expert analysis failed; scores preserved')
 if any(v['phase'] not in ('complete','complete_cached') for v in state['panels'].values()):
  raise RuntimeError('Expert evaluation incomplete; preserve outputs and inspect state')
if __name__=='__main__':main()
