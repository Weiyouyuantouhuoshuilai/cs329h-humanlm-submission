"""Fetch pinned private Hub archives. Weights/data are restricted to /workspace; analysis may be local."""
import argparse,hashlib,json,sys,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.io import read_json

def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['weights','restart-assets','analysis'],required=True);ap.add_argument('--destination');ap.add_argument('--execute',action='store_true');a=ap.parse_args();cfg=read_json(ROOT/'configs/hf_archive.json');kind='model' if a.kind=='weights' else 'research';spec=cfg[kind]
 dest=Path(a.destination).expanduser().resolve() if a.destination else Path('/workspace/humanlm-cache/models/opinion-step403' if a.kind=='weights' else '/workspace/humanlm-cache/hf-downloads/'+a.kind)
 if a.kind!='analysis' and (not dest.is_relative_to(Path('/workspace')) or not ROOT.resolve().is_relative_to(Path('/workspace'))):raise RuntimeError('Model weights and training assets may only be downloaded on a Pod under /workspace; local downloads are forbidden')
 if not a.execute:print(json.dumps({'kind':a.kind,'repo':spec['repo_id'],'revision':spec['revision'],'destination':str(dest),'network_calls':0}));return
 from humanlm_project.credentials import project_environment
 from huggingface_hub import hf_hub_download,snapshot_download
 token=project_environment(ROOT,required=('HF_TOKEN',))['HF_TOKEN'];dest.mkdir(parents=True,exist_ok=True)
 if a.kind=='weights':
  snapshot_download(spec['repo_id'],repo_type='model',revision=spec['revision'],token=token,local_dir=dest)
  m=read_json(dest/'ARCHIVE_MANIFEST.json')
  for n,v in m['files'].items():assert (dest/n).stat().st_size==v['bytes'] and sha(dest/n)==v['sha256'],n
 else:
  mp=hf_hub_download(spec['repo_id'],'ARCHIVE_MANIFEST.json',repo_type='dataset',revision=spec['revision'],token=token,local_dir=dest);m=read_json(mp)
  names=['restart_assets.tar.gz'] if a.kind=='restart-assets' else [n for n in m['files'] if n.startswith('completed_')]
  for n in names:
   p=Path(hf_hub_download(spec['repo_id'],n,repo_type='dataset',revision=spec['revision'],token=token,local_dir=dest));assert p.stat().st_size==m['files'][n]['bytes'] and sha(p)==m['files'][n]['sha256'],n
   if a.kind=='restart-assets':
    with tarfile.open(p,'r:gz') as ar:
     members=ar.getmembers()
     allowed=['artifacts/training-bootstrap/runtime-v8','external/humanlm','data/training/opinion-50p','data/validation_panel_500.json','configs/validation_manifest.json','artifacts/runpod-migration/pip-freeze.txt']
     for z in members:
      rel=Path(z.name);target=ROOT/rel
      assert not rel.is_absolute() and '..' not in rel.parts and not z.issym() and not z.islnk(),z.name
      assert any(z.name==x or z.name.startswith(x+'/') for x in allowed),z.name
      assert target.resolve().is_relative_to(ROOT.resolve()),z.name
      if z.isfile() and target.exists():
       with ar.extractfile(z) as f:expected=hashlib.file_digest(f,'sha256').hexdigest()
       assert target.is_file() and sha(target)==expected,'Existing asset differs; refusing overwrite: '+z.name
     ar.extractall(ROOT,members=members,filter='data')
 print(json.dumps({'status':'verified','kind':a.kind,'repo':spec['repo_id'],'revision':spec['revision'],'destination':str(dest),'training_started':False}))
if __name__=='__main__':main()
