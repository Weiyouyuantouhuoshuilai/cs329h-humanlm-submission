"""Restore the frozen audit supplement on a Pod. Never runs training or downloads models by default."""
import argparse,hashlib,json,os,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def extract(archive,destination):
 destination.mkdir(parents=True,exist_ok=True)
 with tarfile.open(archive,'r:gz') as t:
  members=t.getmembers()
  for m in members:
   rel=Path(m.name);target=destination/rel
   if rel.is_absolute() or '..' in rel.parts or m.issym() or m.islnk() or not target.resolve().is_relative_to(destination.resolve()):raise RuntimeError('Unsafe backup member')
   if m.isfile() and target.exists():
    stream=t.extractfile(m);expected=hashlib.file_digest(stream,'sha256').hexdigest()
    if sha(target)!=expected:raise RuntimeError('Refuse overwriting changed file: '+str(rel))
  t.extractall(destination,members=members,filter='data')
def main():
 p=argparse.ArgumentParser();p.add_argument('--index',type=Path,default=ROOT/'configs/hf_audit_backup.json');p.add_argument('--destination',type=Path,default=Path('/workspace/cs329h-reproduction-audit'));p.add_argument('--env-file',type=Path);p.add_argument('--execute',action='store_true');a=p.parse_args();index=json.loads(a.index.read_text());dest=a.destination.resolve()
 if not a.execute:print(json.dumps({'mode':'prepare_only','destination':str(dest),'repo_id':index['audit']['repo_id'],'revision':index['audit']['revision'],'models_downloaded':False}));return
 if not dest.is_relative_to(Path('/workspace')):raise RuntimeError('Research datasets may only be restored on a Pod under/workspace')
 token=os.environ.get('HF_TOKEN')
 if a.env_file:
  from dotenv import dotenv_values
  token=dotenv_values(a.env_file).get('HF_TOKEN')
 if not token:raise RuntimeError('HF_TOKEN missing; use project.env via--env-file, never put key in CLI')
 from huggingface_hub import hf_hub_download
 spec=index['audit'];cache=dest.parent/(dest.name+'-downloads');cache.mkdir(exist_ok=True)
 files={}
 for name,meta in spec['files'].items():
  path=Path(hf_hub_download(spec['repo_id'],spec['path']+'/'+name,repo_type='dataset',revision=spec['revision'],token=token,local_dir=cache))
  if path.stat().st_size!=meta['bytes'] or sha(path)!=meta['sha256']:raise RuntimeError('Backupchecksumfailed:'+name)
  files[name]=path
 extract(files['audit_source.tar.gz'],dest);extract(files['audit_data_evidence.tar.gz'],dest)
 # Restore the prior frozen training assets into the separate original-reference tree.
 base=index['original_research'];path=Path(hf_hub_download(base['repo_id'],'restart_assets.tar.gz',repo_type='dataset',revision=base['revision'],token=token,local_dir=cache))
 if sha(path)!=base['restart_assets_sha256']:raise RuntimeError('Original asset checksum mismatch')
 extract(path,dest/'reference_original')
 manifest=json.loads((dest/'BACKUP_CONTENTS.json').read_text());verified=0
 for rel,meta in manifest['files'].items():
  path=dest/rel
  if not path.is_file() or path.stat().st_size!=meta['bytes'] or sha(path)!=meta['sha256']:raise RuntimeError('Restored member mismatch:'+rel)
  verified+=1
 print(json.dumps({'status':'verified','files':verified,'destination':str(dest),'models_downloaded':False,'training_started':False}),flush=True)
if __name__=='__main__':main()
