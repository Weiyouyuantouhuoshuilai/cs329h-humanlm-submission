"""Reuse pinned VERL image + the same direct-state generator. No Judge calls on GPU."""
import json,os,sys,uuid
from pathlib import Path
import modal
from humanlm_project.io import read_json,write_json,digest
from humanlm_project.credentials import load_project_env
from humanlm_project.budget import Ledger
ROOT=Path(__file__).resolve().parents[1]
app=modal.App('cs329h-rq1-direct-state-evaluation');volume=modal.Volume.from_name('cs329h-humanlm-training',create_if_missing=False,version=2)
if modal.is_local():
 os.environ.setdefault('HUMANLM_SCIENTIFIC_CONFIG',str(ROOT/'configs/runpod/opinion_joint.json'))
 from infra.modal_evaluation import image as evaluation_image
 image=evaluation_image.env({'HUMANLM_CACHE_ROOT':'/workspace/humanlm-cache'})
else:image=modal.Image.from_registry('verlai/verl@sha256:ca9db41d4cc3a4510685e55961062851273c862d7f6c3e9752bcb85dbe5e31d8')
@app.function(image=image,gpu='A100-80GB:1',cpu=4,memory=65536,timeout=7200,startup_timeout=180,retries=0,max_containers=8,scaledown_window=5,volumes={'/workspace/humanlm-cache':volume})
def generate_direct(manifest_path,protocol_sha256):
 sys.path.insert(0,'/workspace/evaluation');from rq1_direct import generate
 volume.reload();p=Path(manifest_path);assert read_json(p)['protocol_sha256']==protocol_sha256
 result=generate(p,0);volume.commit();return result
@app.local_entrypoint()
def main(manifest:str,compute_authorization:str):
 load_project_env(ROOT,required=('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET'))
 path=Path(manifest).resolve();m=read_json(path);auth=read_json(compute_authorization)
 # Current150USD RQ1 API authorization does NOT authorize new Modal GPU spending.
 assert auth.get('approved') is True and auth['scope']=='rq1-modal-generation' and auth['protocol_sha256']==m['protocol_sha256']
 ledger=Ledger(ROOT/'artifacts/rq1-modal-compute-budget.json',limit=float(auth['gpu_cap_usd']),reserve=0)
 reserve=(7200+180)*2.5/3600;attempt='rq1-modal-'+uuid.uuid4().hex;ledger.reserve_cost(attempt,reserve,'A100-with-cpu-ram-upper')
 prefix='/rq1/'+m['protocol_sha256'];remote=prefix+'/'+m['target'];model_path=Path(m['model']['path']);relative=model_path.relative_to('/workspace/humanlm-cache')
 with volume.batch_upload(force=False) as batch:
  batch.put_directory(model_path,'/'+str(relative));batch.put_file(path,remote+'/manifest.json');batch.put_file(path.parent/'generation_requests.jsonl',remote+'/generation_requests.jsonl');batch.put_file(path.parent.parent/'protocol.json',prefix+'/protocol.json')
 call=generate_direct.spawn('/workspace/humanlm-cache'+remote+'/manifest.json',m['protocol_sha256']);write_json(path.parent/'modal_call.json',{'call_id':call.object_id,'compute_reservation_usd':reserve,'attempt':attempt})
 try:result=call.get(timeout=7500)
 except BaseException:call.cancel(terminate_containers=True);raise
 for name in ['generations.jsonl','generation_result.json','no_repeat_runtime.jsonl']:
  (path.parent/name).write_bytes(b''.join(volume.read_file(remote+'/'+name)))
 print(json.dumps(result))
