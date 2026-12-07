"""Recover exact pinned Q/J0 shards from the existing Modal volume, directly to Pod."""
import os
os.environ['HF_HUB_DISABLE_XET']='1'
import hashlib,json,sys,time,subprocess,concurrent.futures,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if not str(ROOT).startswith('/workspace/'):raise RuntimeError('Pod only')
sys.path.insert(0,str(ROOT/'src'))
from dotenv import dotenv_values
from humanlm_project.io import read_json,write_json,digest
from huggingface_hub import hf_hub_download
env=dotenv_values(ROOT/'.env')
for key in ['MODAL_TOKEN_ID','MODAL_TOKEN_SECRET']:os.environ[key]=env[key]
import modal
volume=modal.Volume.from_name('cs329h-humanlm-training',create_if_missing=False)
spec=read_json(ROOT/'research/assets_archive.json')['public_models']['base']
dest=Path('/workspace/humanlm-cache/models/Qwen3-8B')
prefix='models/Qwen3-8B-jorig-20261204-v1'
def recover(name):
 expected=spec['files'][name]['etag'];p=dest/name
 if p.exists():
  with p.open('rb') as stream:
   if hashlib.file_digest(stream,'sha256').hexdigest()==expected:return
 start=time.time();h=hashlib.sha256();tmp=dest/(name+'.modal.partial')
 with tmp.open('wb') as output:
  for chunk in volume.read_file(prefix+'/'+name):output.write(chunk);h.update(chunk)
 if h.hexdigest()!=expected:raise RuntimeError('Cached Q shard differs from fixed HF revision')
 tmp.replace(p)
 print(json.dumps({'shard':name,'bytes':p.stat().st_size,'seconds':round(time.time()-start,2)}),flush=True)
names=[n for n in spec['files'] if n.endswith('.safetensors')]
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(recover,names))
for name,info in spec['files'].items():
 if name.endswith('.safetensors'):continue
 p=Path(hf_hub_download(spec['repo_id'],name,revision=spec['revision'],token=env['HF_TOKEN'],local_dir=dest))
 blob=b'blob '+str(p.stat().st_size).encode()+b'\0'+p.read_bytes()
 actual=hashlib.sha256(p.read_bytes()).hexdigest() if len(info['etag'])==64 else hashlib.sha1(blob).hexdigest()
 if actual!=info['etag']:raise RuntimeError('Pinned metadata checksum mismatch: '+name)
cache=dest/'.cache'
if cache.exists():
 if not cache.resolve().is_relative_to(dest.resolve()):raise RuntimeError('Unsafe cache path')
 shutil.rmtree(cache)
files={}
for p in sorted(dest.rglob('*')):
 if not p.is_file():continue
 with p.open('rb') as stream:h=hashlib.file_digest(stream,'sha256').hexdigest()
 files[str(p.relative_to(dest))]={'bytes':p.stat().st_size,'sha256':h}
model={'repository':spec['repo_id'],'revision':spec['revision']}
receipt={'status':'passed','model':model,'model_identity':digest({**model,'path':str(dest)}),
 'files':files,'hf_revision':spec['revision'],'restored_weights_from':'existing_verified_Modal_volume'}
write_json(dest.parent/'Qwen3-8B.export_receipt.json',receipt)
print(json.dumps({'Q_ready':True,'files':len(files),'model_bytes':sum(f['bytes'] for f in files.values()),'Judge_calls':0}),flush=True)
