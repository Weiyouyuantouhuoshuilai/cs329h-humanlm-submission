"""Private Pod-to-Hub restart assets and completed analysis archives. No model checkpoint payloads."""
import argparse,datetime,hashlib,json,sys,tarfile,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'evaluation')]
from humanlm_project.credentials import project_environment
from humanlm_project.io import read_json,write_json
from archive_latest_hf import guard,sha
RUN=Path('/workspace/humanlm-cache/runs/opinion-stretch-550-runpod-20261129');STAGE=Path('/workspace/humanlm-cache/hf-research-archive')
BLOCK={'.git','.env','wandb','__pycache__','node_modules','.eval-staging','historical_dataset_blobs','outputs'}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');ap.add_argument('--include400',action='store_true');a=ap.parse_args();env=project_environment(ROOT,required=('HF_TOKEN',));STAGE.mkdir(exist_ok=True)
 if a.include400:assert (RUN/'evaluations/validation_400/summary.json').exists(),'400 scoring is not complete'
 secrets=[v.encode() for k,v in env.items() if any(z in k for z in ['TOKEN','API_KEY','SECRET']) and v and len(v)>=12]
 def filt(info):
  p=Path(info.name)
  if any(z in BLOCK or z.startswith(('.env','global_step_','export_step_')) for z in p.parts) or p.suffix in ['.pt','.bin','.safetensors','.log','.pem','.key']:return None
  if info.issym() or info.islnk():return None
  return info
 def pack(name,items):
  dest=STAGE/name
  if dest.exists():return
  tmp=dest.with_suffix('.partial')
  with tarfile.open(tmp,'w:gz',compresslevel=3) as ar:
   for src,arc in items:
    src=Path(src)
    if not src.exists():raise FileNotFoundError(str(src))
    # Text payloads may contain private examples, but never API secrets.
    files=src.rglob('*') if src.is_dir() else [src]
    for p in files:
     if not p.is_file() or p.is_symlink() or p.suffix not in ['.json','.jsonl','.txt','.md','.csv','.py','.sh']:continue
     if any(z in BLOCK for z in p.parts):continue
     carry=b''
     with p.open('rb') as f:
      while chunk:=f.read(1024*1024):
       buf=carry+chunk
       if any(secret in buf for secret in secrets):raise RuntimeError('Credential value found in archive input; stopped before upload')
       carry=buf[-512:]
    ar.add(src,arcname=arc,filter=filt)
  tmp.replace(dest);print(json.dumps({'packed':name,'bytes':dest.stat().st_size}),flush=True)
 restart=['artifacts/training-bootstrap/runtime-v8','external/humanlm','data/training/opinion-50p','data/validation_panel_500.json','configs/validation_manifest.json','artifacts/runpod-migration/pip-freeze.txt']
 pack('restart_assets.tar.gz',[(ROOT/x,x) for x in restart])
 historical=['analysis/output/runpod/rq1','artifacts/rq1-direct-v1','artifacts/runpod-bootstrap/evaluations']
 pack('completed_analysis_parent276.tar.gz',[(ROOT/x,x) for x in historical])
 pack('completed_analysis_references_and_figures.tar.gz',[(ROOT/'analysis/output/runpod','analysis/output/runpod'),(ROOT/'artifacts/opinion-joint-eight-bootstrap/evaluations','artifacts/opinion-joint-eight-bootstrap/evaluations')])
 parent=RUN.parent/'opinion-joint-276-runpod-20261128'
 parent_items=[(p,'training_runs/'+parent.name+'/'+p.name) for p in parent.iterdir() if p.is_file() and p.suffix in ['.json','.jsonl','.csv','.txt']]
 if (parent/'judge_raw').exists():parent_items.append((parent/'judge_raw','training_runs/'+parent.name+'/judge_raw'))
 pack('completed_training_parent276_metadata.tar.gz',parent_items)
 completed=[(RUN/'evaluations'/('validation_'+str(s)),'continuation/evaluations/validation_'+str(s)) for s in [300,350]]
 for n in ['config.json','resolved_continuation.json','parent_lineage.json','train_metrics.jsonl','task_metrics.jsonl','group_metrics.jsonl','judge_metrics.jsonl','api_budget.json','gpu_samples.csv','training_exit.json','user_pause_verified.json']:
  if (RUN/n).exists():completed.append((RUN/n,'continuation/'+n))
 pack('completed_continuation_training403_panels300_350.tar.gz',completed)
 if a.include400:pack('completed_panel400.tar.gz',[(RUN/'evaluations/validation_400','continuation/evaluations/validation_400')])
 manifest={'training_stopped_step':403,'model_or_optimizer_checkpoints_included':False,'includes_completed_panel400':a.include400,'source_checkout_commit':subprocess.check_output(['git','-C','/workspace/cs329h-code','rev-parse','HEAD'],text=True).strip(),'frozen_scientific_source':'9f19f5c011ac98c253dd80bfdcaeedf30ecd438c70bfd156e01097ef048cb3a6','files':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in STAGE.glob('*.tar.gz')}};write_json(STAGE/'ARCHIVE_MANIFEST.json',manifest)
 (STAGE/'README.md').write_text('---\npretty_name: Private HumanLM restart assets and research results\n---\n# HumanLM-Opinion research archive\n\nPrivate restart assets and completed analysis inputs/results. No model or optimizer checkpoints. Training stopped at403; original276 reproduction remains separate. Raw examples and Judge returns are private research inputs. restart_assets.tar.gz restores generated runtime, pinned upstream recipe, processed train/validation data and environment reference; extract only on a GPU Pod. Historical downloaded dataset blobs and W&B caches are omitted. Matching code is kept in the source-only repository; this payload alone does not authorize training. Panel400 is added only when fully scored.\n')
 if not a.execute:print(json.dumps(manifest));return
 from huggingface_hub import HfApi,get_hf_file_metadata,hf_hub_url
 api=HfApi(token=env['HF_TOKEN']);owner=api.whoami()['name'];repo=owner+'/cs329h-humanlm-research-archive';guard();api.create_repo(repo_id=repo,repo_type='dataset',private=True,exist_ok=True);assert api.repo_info(repo,repo_type='dataset').private
 files=sorted(p for p in STAGE.iterdir() if p.is_file() and p.name in set(manifest['files'])|{'README.md','ARCHIVE_MANIFEST.json'});expected={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in files};write_json(ROOT/'artifacts/hf-archive/research_upload_state.json',{'status':'uploading','repo':repo,'includes_panel400':a.include400,'bytes':sum(x['bytes'] for x in expected.values())})
 api.upload_large_folder(repo_id=repo,repo_type='dataset',folder_path=STAGE,private=True,allow_patterns=list(expected),num_workers=4,print_report_every=60)
 info=api.repo_info(repo,repo_type='dataset');assert info.private
 for name,z in expected.items():
  guard();meta=get_hf_file_metadata(hf_hub_url(repo,name,repo_type='dataset',revision=info.sha),token=env['HF_TOKEN']);assert meta.size==z['bytes'],name
  if len(meta.etag)==64:assert meta.etag==z['sha256'],name
  else:
   p=STAGE/name;h=hashlib.sha1();h.update(('blob '+str(p.stat().st_size)+'\0').encode());h.update(p.read_bytes());assert meta.etag==h.hexdigest(),name
 receipt={'status':'verified','repo_id':repo,'url':'https://huggingface.co/datasets/'+repo,'revision':info.sha,'private':True,'includes_completed_panel400':a.include400,'all_sizes_and_hashes_verified':True,'bytes':sum(z['bytes'] for z in expected.values()),'verified_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()};write_json(ROOT/'artifacts/hf-archive/HF_RESEARCH_UPLOAD_VERIFIED.json',receipt);write_json(ROOT/'artifacts/hf-archive/research_upload_state.json',receipt);print(json.dumps(receipt),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:write_json(ROOT/'artifacts/hf-archive/research_upload_failure.json',{'type':type(e).__name__,'message':str(e)[:400]});raise
