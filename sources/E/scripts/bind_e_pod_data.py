"""Bind E's frozen raw rows and historical validation500 on the Pod; no model calls."""
import hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if not str(ROOT).startswith('/workspace/'):raise RuntimeError('Pod only')
sys.path.insert(0,str(ROOT/'src'))
from dotenv import dotenv_values
from huggingface_hub import HfApi,hf_hub_download
from humanlm_project.io import read_json,write_json,digest
from humanlm_project.research_data import verify_weekend_training_rows
from humanlm_project.rq3.core200 import prepare
import datasets,requests
os.environ['HF_HOME']='/workspace/humanlm-cache/huggingface'
os.environ['HF_DATASETS_CACHE']='/workspace/humanlm-cache/datasets'
env=dotenv_values(ROOT/'.env');token=env['HF_TOKEN']
base=Path('/workspace/humanlm-cache/research/e-core200-v3')
source=base/'inputs/train-source';source.mkdir(parents=True,exist_ok=True)
revision='26afa1a5cfbc2d4318be56ffe0851c29e1b38b81';repository='snap-stanford/humanual-opinion'
blobs=Path('/workspace/research-recovered/reference_original/analysis/output/runpod/rq1/historical_training_audit/historical_dataset_blobs')
files=[];provenance=[]
api=HfApi(token=token)
for item in sorted(api.list_repo_tree(repository,path_in_repo='data',repo_type='dataset',revision=revision),key=lambda x:x.path):
 if not item.path.startswith('data/train-') or not item.path.endswith('.parquet'):continue
 lfs=item.lfs
 sha=lfs['sha256'] if isinstance(lfs,dict) else lfs.sha256
 cached=blobs/(sha+'.parquet')
 path=cached if cached.exists() else base/'public-train'/Path(item.path).name
 if not path.exists():
  path.parent.mkdir(parents=True,exist_ok=True)
  response=requests.get('https://huggingface.co/datasets/'+repository+'/resolve/'+revision+'/'+item.path,
   headers={'Authorization':'Bearer '+token},stream=True,timeout=(20,120))
  response.raise_for_status()
  temporary=path.with_suffix('.direct.partial')
  with temporary.open('wb') as output:
   for chunk in response.iter_content(4*1024*1024):output.write(chunk)
  temporary.replace(path)
  print(json.dumps({'raw_training_file':item.path,'bytes':path.stat().st_size}),flush=True)
 with path.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
 if actual!=sha:raise RuntimeError('Raw train checksum mismatch')
 files.append(str(path));provenance.append({'source':item.path,'sha256':sha,'cached_archive':path==cached})
raw=datasets.Dataset.from_parquet(files)
if len(raw)!=37791:raise RuntimeError('Training cardinality differs')
selected=raw.add_column('__research_source_index',list(range(len(raw)))).shuffle(seed=42).select(range(len(raw)//2))
rows=[]
for sample in selected:
 idx=sample.pop('__research_source_index');h=digest(sample)
 rows.append({'sample_id':digest({'revision':revision,'split':'train','row_index':idx,'row_hash':h}),'source_row':idx,'row_hash':h,**sample})
wm='/workspace/research-recovered/reference_original/data/training/opinion-50p/manifest.json'
proof=verify_weekend_training_rows(rows,read_json(wm))
write_json(source/'samples.json',rows)
write_json(source/'source_manifest.json',{'source':{'repository':repository,'revision':revision,'split':'train','train_subset_percent':50},
 'source_rows':len(raw),'selected_rows':len(rows),'samples_sha256':digest(rows),
 'sample_ids':[x['sample_id'] for x in rows],'selection':'shuffle42_take50percent','weekend_rows_order':proof,'raw_files':provenance})
assets=read_json(ROOT/'research/experiments/rq3/assets.core200.example.json')
assets.update(train_samples=str(source/'samples.json'),train_source_manifest=str(source/'source_manifest.json'),
 validation_samples=str(base/'inputs/validation500/samples.json'),weekend_training_manifest=wm,base_eval_directory=None)
bindings=read_json(ROOT/'research/experiments/rq3/bindings.example.json')
bundle=base/'bundle'
if not bundle.exists():prepare(assets,bindings,bundle)
write_json(base/'actual-assets.json',assets)
print(json.dumps({'bound':True,'training_rows':len(rows),'weekend_rows_order':proof,'validation_rows':500,
 'bundle':str(bundle),'paid_calls':0,'raw_files':provenance}),flush=True)
