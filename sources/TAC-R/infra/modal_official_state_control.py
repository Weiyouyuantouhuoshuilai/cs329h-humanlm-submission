"""One bounded official-checkpoint direct-state control on Modal; no Judge credentials/calls."""
import json,os,sys
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'evaluation')]
from humanlm_project.io import read_json,write_json,digest
app=modal.App('cs329h-official-direct-state-control')
volume=modal.Volume.from_name('cs329h-humanlm-training',create_if_missing=False,version=2)
if modal.is_local():
 os.environ.setdefault('HUMANLM_SCIENTIFIC_CONFIG',str(ROOT/'configs/runpod/opinion_joint.json'))
 from infra.modal_evaluation import image as existing_image
 image=existing_image.env({'HUMANLM_CACHE_ROOT':'/workspace/humanlm-cache'})
else:image=modal.Image.from_registry('verlai/verl@sha256:ca9db41d4cc3a4510685e55961062851273c862d7f6c3e9752bcb85dbe5e31d8')
@app.function(image=image,gpu='A100-80GB:1',cpu=4,memory=65536,timeout=3600,startup_timeout=180,retries=0,max_containers=1,scaledown_window=5,volumes={'/workspace/humanlm-cache':volume})
def generate_official(path,protocol_sha256):
 sys.path.insert(0,'/workspace/evaluation')
 from rq1_direct import generate
 volume.reload();p=Path(path);assert read_json(p)['protocol_sha256']==protocol_sha256
 result=generate(p,0);volume.commit();return result
@app.local_entrypoint()
def main(manifest:str):
 path=Path(manifest).resolve();m=read_json(path);b=path.parent.parent;auth=read_json(b/'compute.authorization.json')
 assert auth['approved'] and auth['scope']=='official-checkpoint-direct-generation' and auth['cap_usd']==6
 assert auth['protocol_sha256']==m['protocol_sha256'] and m['model']['revision']=='4065187f3747cd1730d8fdd6a0b065b687cf3d72'
 entries=read_json(ROOT/'artifacts/runpod-bootstrap/evaluation_gpu_budget.json')['entries']
 assert any(x['key']=='official-direct-control-v1' and x['reserved_usd']==6 for x in entries),'Reserve shared cost before Modal build or allocation'
 assert not (path.parent/'generation_result.json').exists(),'Use existing control outputs; no duplicate GPU invocation'
 prefix='/official-state-control-v1';remote=prefix+'/'+m['target'];model=Path(m['model']['path']);relative=model.relative_to('/workspace/humanlm-cache')
 with volume.batch_upload(force=False) as batch:
  batch.put_directory(model,'/'+str(relative));batch.put_file(path,remote+'/manifest.json');batch.put_file(path.parent/'generation_requests.jsonl',remote+'/generation_requests.jsonl');batch.put_file(b/'protocol.json',prefix+'/protocol.json')
 call=generate_official.spawn('/workspace/humanlm-cache'+remote+'/manifest.json',m['protocol_sha256'])
 write_json(path.parent/'modal_call.json',{'call_id':call.object_id,'shared_reservation_usd':6,'timeout_seconds':3600,'runpod_gpu_used':False})
 try:result=call.get(timeout=3900)
 except BaseException:call.cancel(terminate_containers=True);raise
 for name in ('generations.jsonl','generation_result.json','no_repeat_runtime.jsonl'):
  (path.parent/name).write_bytes(b''.join(volume.read_file(remote+'/'+name)))
 assert result['records']==3000
 write_json(path.parent/'remote_result.json',result);print(json.dumps(result),flush=True)
