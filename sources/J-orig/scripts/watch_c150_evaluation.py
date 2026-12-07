"""Export and evaluate the authorized C150 endpoint; original deadline and protocol."""
import os,sys,time,pathlib,json,traceback
C=pathlib.Path('/workspace/jcn-control');P=pathlib.Path('/workspace/cs329h-research-cn-20261203');os.environ['HUMANLM_RESEARCH_PROJECT']=str(P);sys.path.insert(0,str(C))
from jcn_common import setup,update_auth,eval_auth,generate,score
setup()
from humanlm_project.io import read_json,write_json,digest
from humanlm_project.research_jobs import prepare_eval
import humanlm_project.research_export as exporter
ROOT=pathlib.Path('/workspace/humanlm-cache/research');run=ROOT/'runs/rq2-c-ossm-cont150-v1';state=C/'C150-evaluation-state.json'
def event(phase,**kw):write_json(state,{'phase':phase,'unix_time':time.time(),**kw})
try:
 event('waiting_for_complete_checkpoint150')
 while True:
  a=read_json(C/'stage.json')
  if time.time()>=a['deadline_unix']:event('deadline_preserved_without_new_calls');raise SystemExit(0)
  p=run/'latest_checkpointed_iteration.txt'
  if p.exists() and int(p.read_text())>=150 and (run/'global_step_150/data.pt').exists():break
  time.sleep(20)
 config=read_json(run/'config.json');bindings=read_json(run/'bindings.json');spec=read_json(run/'launch.json')
 if digest(config)!=spec['config_sha256'] or digest(bindings)!=spec['bindings_sha256']:raise ValueError('Saved actual C continuation specification changed')
 def actual_compiled(c,b):
  if digest(c)!=spec['config_sha256'] or digest(b)!=spec['bindings_sha256']:raise ValueError('Different continuation specification')
  return spec
 exporter.compile_launch=actual_compiled
 def auth(a):
  a['actions']['export/'+config['run_id']]=spec['authorization_identity'];a['export_steps_by_run'][config['run_id']]=[150];return a
 a=update_auth(auth);event('exporting_actual_continuation_checkpoint150')
 proof=run/'export_verification_step_150.json'
 receipt=read_json(proof) if proof.exists() else exporter.export(config,bindings,a,150,run/'export_step_150')
 job=read_json(C/'C0-repeat-job.json');job.update(model=receipt['model'],target='C150',output=str(ROOT/'evaluations/C150'),deadline_unix=a['deadline_unix'],reuse_generation_files=[])
 out=pathlib.Path(job['output'])
 if not (out/'manifest.json').exists():prepare_eval(job,a)
 event('independent_Modal_fixed500_generation');generate(out,receipt)
 event('CPU_Crusoe_scoring_same_RQ2_protocol');summary=score(out)
 event('complete',summary=summary)
except BaseException as exc:
 if isinstance(exc,SystemExit):raise
 event('failed_preserved',error_type=type(exc).__name__);raise