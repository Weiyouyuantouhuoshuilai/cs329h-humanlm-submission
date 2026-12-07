"""Evaluate fixed500 Q0 and J-fix checkpoints on Modal while Pod training continues."""
import sys,time,json,subprocess,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from jcn_common import R,CTL,DATA,setup,prepare_eval,generate,update_auth
setup()
from humanlm_project.io import read_json,write_json
from humanlm_project.protocol import STATES
from humanlm_project.research import Q
from humanlm_project.research_export import export
state={'requested_steps':[0,25,75,125,175,225,276],'panels':{},'tasks':['response',*STATES],'panel_size':500}
write_json(CTL/'jfix-evaluation-watch.json',state)
state_lock=threading.RLock()
pool=ThreadPoolExecutor(max_workers=2);futures={};scorers={}
def event(label,phase,**kw):
 with state_lock:
  state['panels'][label]={'phase':phase,'unix_time':time.time(),**kw};write_json(CTL/'jfix-evaluation-watch.json',state);print(label,phase,flush=True)
def endpoint(step):
 label=f'Jfix{step}'
 if step==0:
  model={**Q,'path':'/workspace/humanlm-cache/models/Qwen3-8B'};receipt=read_json('/workspace/humanlm-cache/models/Qwen3-8B.export_receipt.json')
 else:
  c=read_json(CTL/'J-fix.json');b=read_json(CTL/'J-fix.bindings.json');a=read_json(CTL/'stage.json');base=Path(c['resources']['storage_root'])/'runs'/c['run_id'];proof=base/f'export_verification_step_{step}.json'
  event(label,'exporting_committed_checkpoint')
  receipt=read_json(proof) if proof.exists() else export(c,b,a,step,base/f'export_step_{step}');model=receipt['model']
 event(label,'preparing_fixed500')
 out=prepare_eval(label,model,['response',*STATES]);event(label,'modal_generation_or_collection')
 generate(out,receipt)
 event(label,'cpu_judge_8_shards')
 log=(CTL/(label+'-scoring.log')).open('a');p=subprocess.Popen([sys.executable,str(CTL/'jcn_common.py'),'score',str(out)],cwd=R,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 return out,p
futures[0]=pool.submit(endpoint,0);submitted={0}
while True:
 a=read_json(CTL/'stage.json')
 if time.time()>a['deadline_unix']:print('EVALUATION_STAGE_DEADLINE; receipts and completed results preserved',flush=True);break
 c=read_json(CTL/'J-fix.json');run=Path(c['resources']['storage_root'])/'runs'/c['run_id'];last=run/'latest_checkpointed_iteration.txt';latest=int(last.read_text()) if last.exists() else 0
 for step in state['requested_steps'][1:]:
  if step in submitted:continue
  cp=run/f'global_step_{step}'
  if latest>=step and (cp/'data.pt').exists():futures[step]=pool.submit(endpoint,step);submitted.add(step)
 for step,f in list(futures.items()):
  if not f.done():continue
  try:out,p=f.result();scorers[step]=(out,p)
  except Exception as e:event(f'Jfix{step}','failed_requires_reconcile',error_type=type(e).__name__,error=str(e)[:260])
  del futures[step]
 for step,(out,p) in list(scorers.items()):
  if p.poll() is None:continue
  if p.returncode==0 and (out/'summary.json').exists():event(f'Jfix{step}','complete',summary=read_json(out/'summary.json'))
  else:event(f'Jfix{step}','scoring_failed',log=str(CTL/(f'Jfix{step}-scoring.log')))
  del scorers[step]
 if len(submitted)==len(state['requested_steps']) and not futures and not scorers:break
 time.sleep(20)