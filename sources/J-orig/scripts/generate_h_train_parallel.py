"""Use idle Pod GPUs4-7 for frozen-H train-cache inference; never touch J-fix."""
import os,sys,time,json,subprocess,hashlib,shutil
from pathlib import Path
os.environ['HUMANLM_RESEARCH_PROJECT']='/workspace/cs329h-research-cn-20261203'
from jcn_common import R,CTL,DATA,setup
setup()
from humanlm_project.io import read_json,write_json,read_jsonl,digest

if len(sys.argv)>1 and sys.argv[1]=='worker':
 os.environ.update(CUDA_VISIBLE_DEVICES=sys.argv[3],WANDB_MODE='disabled',OMP_NUM_THREADS='4',HUMANLM_PARSER_SOURCE=str(R/'external/humanlm/humanlm/reward_function.py'),VLLM_PORT_ALLOCATOR_FILE='/workspace/humanlm-cache/research/shared/vllm_port_counter.txt')
 from continuation_worker import generate
 result=generate(sys.argv[2]);print(json.dumps(result),flush=True);raise SystemExit(0)

import psutil,modal
parent=Path('/workspace/humanlm-cache/research/evaluations/h-train-states');manifest=read_json(parent/'manifest.json');requests=read_jsonl(parent/'generation_requests.jsonl');assert len(requests)==24576
assert not Path('/workspace/humanlm-cache/research/runs/rq2-c-ossm-v1/train_metrics.jsonl').exists()
# Stop only CPU workflow orchestration/collection; its Modal call is separately cancelled.
for p in psutil.process_iter(['pid','cmdline']):
 args=p.info['cmdline'] or []
 if '/workspace/jcn-control/run-cn-workflow.py' in args and p.pid!=os.getpid():
  try:p.terminate()
  except psutil.NoSuchProcess:pass
vol=modal.Volume.from_name('cs329h-humanlm-training',create_if_missing=False,version=2);old=read_json(parent/'modal_call.json');discarded=DATA/'cache-local/discarded-modal';discarded.mkdir(parents=True,exist_ok=True)
try:
 with (discarded/'generations.jsonl').open('wb') as f:
  for chunk in vol.read_file(old['prefix']+'/generations.jsonl'):f.write(chunk)
except FileNotFoundError:pass
modal.FunctionCall.from_id(old['call_id']).cancel(terminate_containers=True)
write_json(discarded/'cancelled_call.json',{**old,'cancelled_unix':time.time(),'used_in_training':False,'reason':'Use four idle prepaid Pod GPUs; avoid two-hour single-GPU cache delay'})
print('CANCELLED_SINGLE_MODAL_CACHE; JFIX_UNTOUCHED',flush=True)
from humanlm_project.research_evaluation import generation_manifest
samples=read_json('/workspace/humanlm-cache/research/pools/rq2/samples.json');ids=[x['sample_id'] for x in samples];children=[];started=time.time()
for i in range(4):
 selected=set(ids[i::4]);qs=[q for q in requests if q['sample_id'] in selected];ss=[s for s in samples if s['sample_id'] in selected];proto={**manifest['protocol'],'panel_sha256':digest(ss)}
 m=generation_manifest(target=f'h-train-pod-{i}',model=manifest['model'],protocol=proto,requests=qs,sample_count=len(ss),deadline_unix=manifest['deadline_unix']);m['evaluation_backend']='runpod-training-cache';m['parent_manifest_sha256']=digest(manifest)
 out=DATA/'cache-local'/f'gpu-{4+i}';out.mkdir(parents=True,exist_ok=True);write_json(out/'manifest.json',m);(out/'generation_requests.jsonl').write_text(''.join(json.dumps(q)+'\n' for q in qs))
 env={**os.environ,'CUDA_VISIBLE_DEVICES':str(4+i),'WANDB_MODE':'disabled','OMP_NUM_THREADS':'4'};log=(out/'console.log').open('a');p=subprocess.Popen([sys.executable,__file__,'worker',str(out/'manifest.json'),str(4+i)],cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);children.append((out,p));print('POD_CACHE_WORKER_STARTED',4+i,p.pid,len(qs),flush=True)
write_json(CTL/'cache-local-processes.json',{'started_unix':started,'workers':[{'directory':str(o),'pid':p.pid,'gpu':4+i} for i,(o,p) in enumerate(children)],'discarded_modal_call':old['call_id'],'model':manifest['model'],'decoding_unchanged':True,'all_new_cache_from_same_Pod_environment':True})
while any(p.poll() is None for _,p in children):
 counts=[]
 for out,p in children:
  f=out/'generation_progress.json';counts.append(read_json(f)['records'] if f.exists() else 0)
 write_json(CTL/'cache-local-progress.json',{'records':sum(counts),'requested':24576,'per_gpu':counts,'seconds':time.time()-started,'unix_time':time.time()});print('POD_CACHE_PROGRESS',sum(counts),'/24576',flush=True);time.sleep(20)
if any(p.returncode for _,p in children):raise RuntimeError('Cache worker failure; preserve outputs and inspect individual console logs')
rows=[r for out,_ in children for r in read_jsonl(out/'generations.jsonl')];index={g['cache_key']:g for g in rows};assert len(index)==len(requests)
for q in requests:
 g=index[q['cache_key']];assert all(g.get(k)==v for k,v in q.items())
 if g['status']=='generated':assert hashlib.sha256(g['raw_generation'].encode()).hexdigest()==g['generation_sha256']
(parent/'generations.jsonl').write_text(''.join(json.dumps(index[q['cache_key']])+'\n' for q in requests))
for name in ['no_repeat_runtime.jsonl']:
 (parent/name).write_text(''.join((out/name).read_text() for out,_ in children if (out/name).exists()))
receipt={'state':'collected','records':len(rows),'judge_calls':0,'source':'RunPod_four_idle_GPUs_training_cache','execution_backend_override':'Original manifest planned Modal; actual execution is this explicit local cache receipt','manifest_sha256':digest(manifest),'generations_sha256':hashlib.sha256((parent/'generations.jsonl').read_bytes()).hexdigest(),'discarded_modal_call':old['call_id'],'seconds':time.time()-started,'workers':[str(out) for out,_ in children]};write_json(parent/'generation_result.json',receipt);write_json(parent/'local_cache_receipt.json',receipt)
log=(CTL/'run-cn-workflow-after-cache.log').open('a');p=subprocess.Popen([sys.executable,str(CTL/'run-cn-workflow.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True);print('CACHE_COMPLETE; CN_WORKFLOW_RESUMED',p.pid,flush=True)