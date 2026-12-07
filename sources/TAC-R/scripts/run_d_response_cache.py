#!/usr/bin/env python3
"""Generate the complete D200 train-state cache on the existing eight Pod GPUs."""
import argparse,json,os,sys,time,subprocess,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed,ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'evaluation')]
from humanlm_project.io import read_json,write_json,read_jsonl,digest
from humanlm_project.protocol import STATES
from humanlm_project.research_evaluation import requests_for,generation_manifest,request_protocol_identity
from humanlm_project.research_data import build_state_cache
from humanlm_project.identity_mode import set_identity_fix
from humanlm_project.identity import configure_manifest
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--control',default='/workspace/d-response-native-control-20261204')
p.add_argument('--batch-size',type=int,default=64)
a=p.parse_args();C=Path(a.control)
assets=read_json(C/'bundle/assets.json');root=Path(assets['storage_root']);state_file=C/'cache-state.json'
if (root/'caches/d200-train.json').exists():print('TRAIN_CACHE_ALREADY_COMPLETE',flush=True);sys.exit(0)
set_identity_fix(False);configure_manifest(assets['identity_manifest'])
def status(phase,**kw):
 write_json(state_file,{'phase':phase,'updated_unix':time.time(),**kw});print(json.dumps({'phase':phase,**kw}),flush=True)
status('preparing_complete_training_pool')
samples=read_json(assets['train_samples']);model=read_json(assets['predictor_receipt'])['model']
def render_chunk(payload):
 i,chunk,model=payload
 pp,rr=requests_for(chunk,model,split='train',recipe=ROOT/'external/humanlm/humanlm',tasks=list(STATES))
 return i,pp,rr
import multiprocessing
groups=[samples[i::16] for i in range(16)]
with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('fork')) as pool:
 rendered=list(pool.map(render_chunk,[(i,chunk,model) for i,chunk in enumerate(groups)]))
proto={**rendered[0][1],'panel_sha256':digest(samples)}
order={row['sample_id']:i for i,row in enumerate(samples)}
tasks_order={task:i for i,task in enumerate(STATES)}
req=[q for _,_,rr in rendered for q in rr]
req.sort(key=lambda q:(order[q['sample_id']],tasks_order[q['task']]))
assert all(q['protocol_hash']==request_protocol_identity(proto) for q in req)

cache_root=root/'cache-generation';cache_root.mkdir(parents=True,exist_ok=True)
auth=C/'stage.json'
deadline=read_json(auth)['deadline_unix'] if auth.exists() else time.time()+24*3600
manifest=generation_manifest(target='Dresponse-train-cache',model=model,protocol=proto,requests=req,sample_count=len(samples),deadline_unix=deadline)
manifest['evaluation_backend']='runpod-cache'
write_json(cache_root/'manifest.json',manifest)
(cache_root/'generation_requests.jsonl').write_text(''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in req))
groups=[samples[i::16] for i in range(16)]
by_id={s['sample_id']:i%16 for i,s in enumerate(samples)}
shard_requests=[[] for _ in range(16)]
for q in req:shard_requests[by_id[q['sample_id']]].append(q)
for i,(ss,rr) in enumerate(zip(groups,shard_requests)):
 out=cache_root/f'shard-{i:02d}';out.mkdir(exist_ok=True)
 pp={**proto,'panel_sha256':digest(ss)}
 mm=generation_manifest(target=f'Dresponse-train-cache-{i:02d}',model=model,protocol=pp,requests=rr,sample_count=len(ss),deadline_unix=deadline)
 mm['evaluation_backend']='runpod-cache'
 write_json(out/'manifest.json',mm)
 (out/'generation_requests.jsonl').write_text(''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in rr))
status('generating',rows=len(samples),requests=len(req),shards=16,gpus=8,batch_size=a.batch_size,judge_calls=0)
gpu_log=(C/'cache-gpu-samples.csv').open('a')
monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit','--format=csv,noheader,nounits','--loop=5'],stdout=gpu_log,stderr=subprocess.DEVNULL)
worker_code="from continuation_worker import generate; import sys; generate(sys.argv[1],batch_size=int(sys.argv[2]))"
def device(gpu):
 for i in [gpu,gpu+8]:
  out=cache_root/f'shard-{i:02d}'
  if (out/'generation_result.json').exists():continue
  env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'PYTHONPATH':str(ROOT/'src')+':'+str(ROOT/'evaluation'),'TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1','HUMANLM_PARSER_SOURCE':str(ROOT/'external/humanlm/humanlm/reward_function.py'),'HUMANLM_OFFICIAL_UTILS':str(ROOT/'external/humanlm/humanlm/utils.py'),'MASTER_ADDR':'127.0.0.1','MASTER_PORT':str(23100+i),'VLLM_WORKER_MULTIPROC_METHOD':'spawn'}
  with (out/'worker.log').open('a') as log:
   proc=subprocess.Popen([sys.executable,'-c',worker_code,str(out/'manifest.json'),str(a.batch_size)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
   write_json(out/'worker.json',{'pid':proc.pid,'gpu':gpu,'started_unix':time.time(),'batch_size':a.batch_size})
   rc=proc.wait()
   if rc:raise RuntimeError(f'Cache shard{i} failed with code{rc}; preserve log '+str(out/'worker.log'))
  print('CACHE_SHARD_COMPLETE',i,flush=True)
 return gpu
try:
 with ThreadPoolExecutor(max_workers=8) as pool:
  for future in as_completed([pool.submit(device,i) for i in range(8)]):future.result()
finally:
 monitor.terminate();monitor.wait(timeout=10);gpu_log.close()
status('building_frozen_cache')
generations=[]
for i in range(16):generations.extend(read_jsonl(cache_root/f'shard-{i:02d}/generations.jsonl'))
(cache_root/'generations.jsonl').write_text(''.join(json.dumps(g,ensure_ascii=False)+'\n' for g in generations))
predictor={k:v for k,v in model.items() if k!='path'}
protocol={'prompt_sha256':request_protocol_identity(proto),'decoding':manifest['decoding'],'parser':proto['native_parser_sha256']}
cache,coverage=build_state_cache(samples,req,generations,split='train',predictor=predictor,expected_protocol=protocol,manifest=manifest)
write_json(root/'caches/d200-train.coverage.json',coverage)
if coverage['missing_ids']:
 status('incomplete_requires_explicit_repair',**coverage);raise RuntimeError('State cache missing rows; do not silently drop')
write_json(root/'caches/d200-train.json',cache)
write_json(root/'caches/d200-train.expected.json',{'predictor':predictor,**protocol})
status('complete',rows=len(cache),requests=len(generations),judge_calls=0)
