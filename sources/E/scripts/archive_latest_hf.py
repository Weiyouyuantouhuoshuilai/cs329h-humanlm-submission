"""Pod-only private archive of latest model weights. No training, Judge or local downloads."""
import argparse,datetime,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'evaluation')]
from humanlm_project.credentials import project_environment
from humanlm_project.io import read_json,write_json
from continue_opinion import costs
RUN=Path('/workspace/humanlm-cache/runs/opinion-stretch-550-runpod-20261129')
OUT=ROOT/'artifacts/hf-archive'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def guard():
 cfg=read_json(RUN/'config.json');clock=read_json(RUN/'stage_clock.json');total=costs(cfg)
 if total>=1250 or total-clock['prior_total_upper_usd']>=650 or time.time()>clock['first_execution_unix']+10*3600:raise RuntimeError('Existing stage budget/time limit reached; preserve files')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');ap.add_argument('--repo');a=ap.parse_args()
 proof=read_json(RUN/'export_verification_step_403.json');assert proof['status']=='passed'
 assert read_json(RUN/'training_exit.json')['returncode']==0 and (RUN/'user_pause_request.json').exists()
 folder=RUN/'export_step_403';files=[p for p in folder.iterdir() if p.is_file()]
 if not a.execute:print(json.dumps({'step':403,'weight_export_bytes':sum(p.stat().st_size for p in files),'optimizer_included':False,'upload_started':False}));return
 from huggingface_hub import HfApi,get_hf_file_metadata,hf_hub_url
 env=project_environment(ROOT,required=('HF_TOKEN',));api=HfApi(token=env['HF_TOKEN']);owner=api.whoami()['name'];repo=a.repo or owner+'/cs329h-humanlm-opinion-latest';assert repo.startswith(owner+'/')
 guard();api.create_repo(repo_id=repo,repo_type='model',private=True,exist_ok=True);assert api.repo_info(repo,repo_type='model').private
 (folder/'README.md').write_text('---\nbase_model: Qwen/Qwen3-8B\nlibrary_name: transformers\ntags:\n- grpo\n- humanlm\n- research\n---\n# HumanLM-Opinion exploration: step403\n\nPrivate export of the user-stopped continuation at global step403. These are model/tokenizer weights only, not an optimizer-resume checkpoint and not the authors released model. The original276-step reproduction remains a separate experiment. New training from these weights starts new optimizer and data progression. For the original recipe, retain the original Qwen3-8B KL reference. No claim of bit-identical remote generation or Judge outputs.\n')
 files=sorted(p for p in folder.iterdir() if p.is_file() and p.name!='ARCHIVE_MANIFEST.json');manifest={'step':403,'scope':'model_weights_and_tokenizer_only','optimizer_included':False,'full_state_resume_supported':False,'base_model':'Qwen/Qwen3-8B','base_revision':'b968826d9c46dd6066d109eabc6255188de91218','files':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in files},'export_verification':proof}
 write_json(folder/'ARCHIVE_MANIFEST.json',manifest);files.append(folder/'ARCHIVE_MANIFEST.json');expected={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in files}
 write_json(OUT/'model_upload_state.json',{'status':'uploading','repo':repo,'private':True,'files':len(files),'bytes':sum(x['bytes'] for x in expected.values()),'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()});print(json.dumps({'status':'uploading','repo':repo,'bytes':sum(x['bytes'] for x in expected.values())}),flush=True)
 guard();api.upload_large_folder(repo_id=repo,repo_type='model',folder_path=folder,private=True,allow_patterns=list(expected),num_workers=4,print_report=True,print_report_every=60)
 info=api.repo_info(repo,repo_type='model');assert info.private;revision=info.sha
 for name,z in expected.items():
  guard();remote=get_hf_file_metadata(hf_hub_url(repo,name,revision=revision),token=env['HF_TOKEN']);assert remote.size==z['bytes'],name
  if len(remote.etag)==64:assert remote.etag==z['sha256'],name
  else:
   p=folder/name;h=hashlib.sha1();h.update(('blob '+str(p.stat().st_size)+'\0').encode());h.update(p.read_bytes());assert remote.etag==h.hexdigest(),name
 receipt={'status':'verified','repo_id':repo,'url':'https://huggingface.co/'+repo,'revision':revision,'private':True,'step':403,'model_weights_only':True,'optimizer_included':False,'all_sizes_and_hashes_verified':True,'bytes':sum(z['bytes'] for z in expected.values()),'files':expected,'verified_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()};write_json(OUT/'HF_MODEL_UPLOAD_VERIFIED.json',receipt);write_json(OUT/'model_upload_state.json',receipt);print(json.dumps({k:v for k,v in receipt.items() if k!='files'}),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  OUT.mkdir(parents=True,exist_ok=True);write_json(OUT/'model_upload_failure.json',{'type':type(e).__name__,'message':str(e)[:400],'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()});raise
