"""Export/Modal-generate/native-Haiku-score fixed500 checkpoints as training advances."""
import os,sys,pathlib,time,json,subprocess,traceback,threading,psutil
from concurrent.futures import ThreadPoolExecutor
C=pathlib.Path('/workspace/jcn-closed-control');sys.path.insert(0,str(C))
from jcn_common import setup,R,DATA,prepare_eval,generate,update_auth
setup()
from humanlm_project.io import read_json,write_json,digest
from checkpoint_export_protection import protected_export as export
from humanlm_project.research_jobs import prepare_eval as prepare
from humanlm_project.protocol import STATES
requested={'J-fix':[25,75,125,177,225,276],'C':[25,50,100,150],'N':[25,50]}
state={'requested':requested,'panels':{}};futures={};submitted=set();state_lock=threading.RLock()
# Export promptly before native checkpoint rotation; remote generation/scoring are independent.
pool=ThreadPoolExecutor(max_workers=12)
def event(label,phase,**extra):
 with state_lock:
  state['panels'][label]={'phase':phase,'unix_time':time.time(),**extra};write_json(C/'evaluation-watch.json',state);print(label,phase,flush=True)
def endpoint(role,step):
 label=('Jfix' if role=='J-fix' else role)+str(step);cfg=read_json(C/(role+'.json'));bindings=read_json(C/(role+'.bindings.json'));base=pathlib.Path(cfg['resources']['storage_root'])/'runs'/cfg['run_id']
 def grant(a):
  spec=read_json(C/(role+'.launch.json'))
  a['actions']['export/'+cfg['run_id']]=spec['authorization_identity']
  a.setdefault('export_steps_by_run',{})[cfg['run_id']]=requested[role]
 a=update_auth(grant);event(label,'exporting_saved_checkpoint')
 proof=base/('export_verification_step_'+str(step)+'.json')
 receipt=read_json(proof) if proof.exists() else export(cfg,bindings,a,step,base/('export_step_'+str(step)))
 if role=='C':
  job=read_json('/workspace/jcn-control/C0-repeat-job.json')
  job.update(project_root=str(R),recipe=str(R/'external/humanlm/humanlm'),model=receipt['model'],target=label,output=str(DATA/'evaluations'/label),deadline_unix=a['deadline_unix'],reuse_generation_files=[])
  out=pathlib.Path(job['output'])
  if not (out/'manifest.json').exists():
   prepare(job,a);m=read_json(out/'manifest.json');m['judge_transport_override']='anthropic_direct';write_json(out/'manifest.json',m)
 else:out=prepare_eval(label,receipt['model'],['response',*STATES] if role=='J-fix' else ['response'])
 event(label,'independent_Modal_generation');generate(out,receipt)
 event(label,'Haiku4.5_CPU_scoring')
 log=(C/(label+'-scoring.log')).open('a');proc=subprocess.Popen([sys.executable,str(C/'jcn_common.py'),'score',str(out)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 return proc
class ExistingScorer:
 def __init__(self,pid,out):self.pid=pid;self.out=out
 def poll(self):
  try:
   if psutil.Process(self.pid).status()!=psutil.STATUS_ZOMBIE:return None
  except psutil.NoSuchProcess:pass
  return 0 if (self.out/'summary.json').exists() else 1
scorers={}
# Reattach durable CPU scorers after a scheduler restart, never duplicate their calls.
for role,steps in requested.items():
 for step in steps:
  label=('Jfix' if role=='J-fix' else role)+str(step);out=DATA/'evaluations'/label
  if (out/'summary.json').exists():
   submitted.add((role,step));event(label,'complete_cached');continue
  for proc in psutil.process_iter(['pid','cmdline']):
   argv=proc.info.get('cmdline') or []
   if str(C/'jcn_common.py') in argv and 'score' in argv and str(out) in argv:
    submitted.add((role,step));scorers[label]=ExistingScorer(proc.pid,out);event(label,'reattached_existing_Haiku_scorer',pid=proc.pid);break
while time.time()<read_json(C/'stage.json')['deadline_unix']:
 for role,steps in requested.items():
  cfg=read_json(C/(role+'.json'));base=pathlib.Path(cfg['resources']['storage_root'])/'runs'/cfg['run_id'];p=base/'latest_checkpointed_iteration.txt'
  latest=int(p.read_text()) if p.exists() else 0
  for step in steps:
   key=(role,step)
   if key in submitted:continue
   if latest>=step and ((base/('global_step_'+str(step))/'data.pt').exists() or ((base/('export_verification_step_'+str(step)+'.json')).exists() and (base/('export_step_'+str(step))).exists())):
    submitted.add(key);futures[key]=pool.submit(endpoint,role,step)
 for key,f in list(futures.items()):
  if not f.done():continue
  label=('Jfix' if key[0]=='J-fix' else key[0])+str(key[1])
  try:scorers[label]=f.result()
  except BaseException as exc:event(label,'failed_preserved',error_type=type(exc).__name__,error=str(exc)[:240])
  del futures[key]
 for label,p in list(scorers.items()):
  returncode=p.poll()
  if returncode is None:continue
  event(label,'complete' if returncode==0 else 'scoring_failed_preserved',returncode=returncode);del scorers[label]
 if len(submitted)==sum(map(len,requested.values())) and not futures and not scorers:break
 time.sleep(15)
