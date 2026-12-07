"""Restore E setup assets only on the Pod; no training, generation or Judge calls."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if not str(ROOT).startswith('/workspace/'):raise RuntimeError('Pod only')
sys.path.insert(0,str(ROOT/'src'))
from dotenv import dotenv_values
from huggingface_hub import snapshot_download
from humanlm_project.io import read_json,write_json,digest
env=dotenv_values(ROOT/'.env');token=env['HF_TOKEN']
os.environ.update(HF_HOME='/workspace/humanlm-cache/huggingface',HF_HUB_DISABLE_XET='1')
subprocess.run([sys.executable,str(ROOT/'scripts/restore_audit_backup.py'),
 '--index',str(ROOT/'research/assets_archive.json'),'--destination','/workspace/research-recovered',
 '--env-file',str(ROOT/'.env'),'--execute'],check=True)
spec=read_json(ROOT/'research/assets_archive.json')['public_models']['base']
dest=Path('/workspace/humanlm-cache/models/Qwen3-8B')
snapshot_download(repo_id=spec['repo_id'],revision=spec['revision'],local_dir=dest,token=token,
 ignore_patterns=['*.pt','*.bin','*.onnx','*.gguf'])
files={}
for p in sorted(dest.rglob('*')):
 if not p.is_file():continue
 with p.open('rb') as stream:h=hashlib.file_digest(stream,'sha256').hexdigest()
 files[str(p.relative_to(dest))]={'bytes':p.stat().st_size,'sha256':h}
 expected=spec['files'].get(p.name,{}).get('etag')
 if p.suffix=='.safetensors' and expected and h!=expected:raise RuntimeError('Q shard checksum mismatch')
model={'repository':spec['repo_id'],'revision':spec['revision']}
write_json(dest.parent/'Qwen3-8B.export_receipt.json',{'status':'passed','model':model,
 'model_identity':digest({**model,'path':str(dest)}),'files':files,'hf_revision':spec['revision']})
print(json.dumps({'assets_restored':True,'model_files':len(files),'model_bytes':sum(x['bytes'] for x in files.values()),
 'training_started':False,'Judge_calls':0}),flush=True)
