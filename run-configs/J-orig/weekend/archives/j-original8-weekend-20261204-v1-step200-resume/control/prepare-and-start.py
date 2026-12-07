from pathlib import Path
import os,sys,json,time,subprocess
P=Path('/workspace/cs329h-weekend');C=Path('/workspace/j-original8-control')
os.environ.update(HUMANLM_COMPUTE_BACKEND='runpod')
sys.path[:0]=[str(P/'src'),str(P/'runtime'),str(P/'runtime/recipe'),str(P/'evaluation')]
from humanlm_project.io import read_json,write_json
from humanlm_project.identity_mode import set_identity_fix
from humanlm_project.identity import configure_manifest
from humanlm_project.research_preflight import preflight
set_identity_fix(False);configure_manifest('/workspace/research-recovered/data/identity/manifest.json')
a=read_json(C/'stage.json');cfg=read_json(C/'J-orig.json');b=read_json(C/'J-orig.bindings.json');pj=read_json(C/'bundle/preflight.json')
print('NATIVE_IDENTITY_ASSET_VERIFICATION',flush=True)
preflight(cfg,b,a,model_receipt=read_json(pj['model_receipt']),identity_manifest=pj['identity_manifest'],training_manifest=pj['training_manifest'],judge_probe_receipt=None,output=pj['output'],checks_during_training=True)
env={**os.environ,'PATH':'/workspace/humanlm-env/bin:'+os.environ.get('PATH',''),'PYTHONPATH':str(P/'src')}
log=(C/'training-driver.log').open('a')
proc=subprocess.Popen([sys.executable,'-m','humanlm_project.research_jobs','train','--job',str(C/'bundle/train.json'),'--authorization',str(C/'stage.json'),'--execute'],cwd=P,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,env=env)
log.close();write_json(C/'training-driver.json',{'pid':proc.pid,'started_unix':time.time(),'run_id':cfg['run_id'],'stage_file':str(C/'stage.json')})
log=(C/'evaluation-watch.log').open('a')
watch=subprocess.Popen([sys.executable,str(C/'watch_single_j_endpoints.py'),'--project',str(P),'--control',str(C),'--data','/workspace/humanlm-cache/research/weekend-original'],cwd=P,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,env=env)
log.close();write_json(C/'evaluation-watch.pid.json',{'pid':watch.pid,'started_unix':time.time()})
print(json.dumps({'train_pid':proc.pid,'eval_pid':watch.pid,'run_id':cfg['run_id']}),flush=True)
