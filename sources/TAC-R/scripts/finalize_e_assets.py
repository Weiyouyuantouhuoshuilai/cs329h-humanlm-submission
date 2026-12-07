"""Finish E asset binding using existing frozen Pod/Modal assets, without model calls."""
import os,json,sys,hashlib,concurrent.futures
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if not str(ROOT).startswith('/workspace/'):raise RuntimeError('Pod only')
sys.path.insert(0,str(ROOT/'src'))
from dotenv import dotenv_values
for k,v in dotenv_values(ROOT/'.env').items():
 if k.startswith('MODAL_'):os.environ[k]=v
import modal
from humanlm_project.io import read_json,write_json,digest
from humanlm_project.research_data import verify_weekend_training_rows
from humanlm_project.rq3.core200 import prepare,verify_base
v=modal.Volume.from_name('cs329h-humanlm-training',create_if_missing=False)
base=Path('/workspace/humanlm-cache/research/e-core200-v3')
prefix='research/e-core200-transfer-20261204'
jobs=[('train-source/'+n,base/'inputs/train-source'/n) for n in ['samples.json','source_manifest.json']]
jobs += [('Jorig0/'+n,Path('/workspace/restored-j-orig/evaluations/Jorig0')/n) for n in
 ['manifest.json','samples.json','generation_requests.jsonl','generations.jsonl','scores.jsonl','summary.json']]
def copy(job):
 name,dest=job;dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix(dest.suffix+'.modal-transfer')
 with tmp.open('wb') as f:
  for chunk in v.read_file(prefix+'/'+name):f.write(chunk)
 tmp.replace(dest);print(json.dumps({'copied':name,'bytes':dest.stat().st_size}),flush=True)
if '--skip-copy' not in sys.argv:
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(copy,jobs))
rows=read_json(base/'inputs/train-source/samples.json')
sm=read_json(base/'inputs/train-source/source_manifest.json')
if digest(rows)!=sm['samples_sha256']:raise RuntimeError('Raw source receipt mismatch')
wm='/workspace/research-recovered/reference_original/data/training/opinion-50p/manifest.json'
proof=verify_weekend_training_rows(rows,read_json(wm))
assets=read_json(ROOT/'research/experiments/rq3/assets.core200.example.json')
assets.update(train_samples=str(base/'inputs/train-source/samples.json'),
 train_source_manifest=str(base/'inputs/train-source/source_manifest.json'),
 validation_samples=str(base/'inputs/validation500/samples.json'),weekend_training_manifest=wm,
 base_eval_directory='/workspace/restored-j-orig/evaluations/Jorig0')
bindings=read_json(ROOT/'research/experiments/rq3/bindings.example.json')
bundle=base/'bundle'
if not bundle.exists():prepare(assets,bindings,bundle)
plan=read_json(bundle/'plan.json')
from humanlm_project.identity import configure_manifest
from humanlm_project.identity_mode import set_identity_fix
configure_manifest(assets['identity_manifest']);set_identity_fix(False)
reuse=verify_base(assets['base_eval_directory'],plan['runs'][0]['config'],assets['validation_samples'],assets['evaluation_recipe'])
write_json(base/'base-reuse-proof.json',reuse)
write_json(base/'actual-assets.json',assets)
write_json(base/'actual-binding-proof.json',{'raw_rows':len(rows),'weekend_order':proof,'validation500_sha256':digest(read_json(assets['validation_samples'])),'base_reuse':reuse,'paid_calls':0})
print(json.dumps({'E_ready':True,'rows':len(rows),'same_weekend_order':True,'Q0_reuse':reuse,'bundle':str(bundle)}),flush=True)
