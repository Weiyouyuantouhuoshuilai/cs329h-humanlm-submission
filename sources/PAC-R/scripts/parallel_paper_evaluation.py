"""Resume the ungenerated Paper test suffix on eight single-GPU workers.
Original outputs are frozen at a completed16-row boundary; no score-based selection.
"""
import datetime,fcntl,hashlib,json,os,signal,subprocess,sys,time,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'evaluation'))
from humanlm_project.io import read_json,write_json,append_jsonl,digest
from humanlm_project.credentials import project_environment
from humanlm_project.training_runtime import require_authorization
from joint_runtime import read_jsonl,native_response
cfg=read_json(ROOT/'configs/runpod/opinion_joint.json');base=ROOT/cfg['preflight_dir'];run=Path('/workspace/humanlm-cache/runs')/cfg['run_id'];target='paper_test';out=base/'evaluations'/target;live=run/'evaluations'/target
manifest=read_json(out/'manifest.json');requests=read_jsonl(out/'generation_requests.jsonl');expected={x['cache_key']:x for x in requests}
assert manifest['sample_count']==3364 and manifest['checkpoint_step']==175 and digest(requests)==manifest['requests_sha256']
require_authorization(cfg,ROOT/cfg['authorization_file'])
transition=out/'parallel_transition';transition.mkdir(exist_ok=True)
env=project_environment(ROOT,required=('ANTHROPIC_API_KEY',));env.update(PATH='/workspace/humanlm-env/bin:'+env.get('PATH',''),PYTHONPATH=str(ROOT/'src')+':'+str(ROOT)+':'+str(ROOT/'evaluation'),HUMANLM_SCIENTIFIC_CONFIG=str(ROOT/'configs/runpod/opinion_joint.json'))
clock=read_json(base/'execution_clock.json');deadline=datetime.datetime.fromisoformat(clock['first_authorized_execution_utc']).timestamp()+86400
workers=[]
def cost():
 def usd(p):return sum(x['actual_usd'] if x.get('actual_usd') is not None else x['reserved_usd'] for x in read_json(p).get('entries',[])) if p.exists() else 0
 return 55+max(0,time.time()-datetime.datetime.fromisoformat('2026-11-28T19:20:00+00:00').timestamp())/3600*17.72+usd(run/'api_budget.json')+usd(base/'evaluation_gpu_budget.json')+sum(usd(p) for p in (base/'evaluations').glob('*/api_budget.json'))
def event(kind,**extra):
 d={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'event':kind,'target':target,'estimated_total_upper_usd':cost(),**extra};append_jsonl(base/'continuation_events.jsonl',d);write_json(base/'parallel_paper_state.json',d);print(json.dumps(d),flush=True)
def guard(extra=0):
 if time.time()>deadline-120 or cost()+extra>450:raise RuntimeError('Original450USD/24h guard closed; preserve all cached rows')
def count(p):
 if not p.exists():return 0
 with p.open('rb') as f:
  fcntl.flock(f,fcntl.LOCK_SH);return f.read().count(b'\n')
def stop_workers():
 for p,log in workers:
  if p.poll() is None:
   try:os.killpg(p.pid,signal.SIGTERM)
   except ProcessLookupError:pass
try:
 guard(60+17.72/2)
 # Freeze only a fully persisted original batch, with the writer excluded by its lock.
 limit=time.time()+180
 while True:
  with (live/'generations.jsonl').open('rb') as f:
   fcntl.flock(f,fcntl.LOCK_EX);data=f.read();prefix=[json.loads(s) for s in data.split(b'\n') if s.strip()]
   if len(prefix)%16==0 or len(prefix)==3364:
    assert len(prefix)<3364,'Generation already complete; no transition needed'
    assert [x['cache_key'] for x in prefix]==[x['cache_key'] for x in requests[:len(prefix)]]
    original_count=len(prefix);(transition/'original_prefix.jsonl').write_bytes(data)
    shutil.copyfile(live/'gpu_samples.csv',transition/'original_gpu_samples.csv')
    runtime=read_jsonl(live/'no_repeat_runtime.jsonl');prefix_generated=sum(x.get('status')=='generated' for x in prefix);assert len(runtime)>=prefix_generated
    write_json(transition/'prefix_receipt.json',{'records':original_count,'sha256':hashlib.sha256(data).hexdigest(),'original_manifest_sha256':digest(manifest),'original_request_sha256':manifest['requests_sha256'],'batch_size':16,'selection':'all original completed rows in request order; no scores consulted'})
    (transition/'original_no_repeat_runtime.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in runtime))
    assert os.getpgid(96002)==96002
    assert 'finish_runpod_reproduction.py' in Path('/proc/96002/cmdline').read_bytes().decode(errors='ignore')
    os.killpg(96002,signal.SIGTERM)
    break
  if time.time()>limit:raise RuntimeError('No safe original batch boundary; left old evaluation intact')
  time.sleep(.05)
 time.sleep(2)
 try:os.killpg(96002,signal.SIGKILL)
 except ProcessLookupError:pass
 # Ensure the retired evaluator released GPU memory before replacement workers start.
 for _ in range(30):
  used=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
  if all(float(x.strip())<1024 for x in used.splitlines() if x.strip()):break
  time.sleep(.5)
 else:raise RuntimeError('Retired evaluator GPU memory not released; preserved original prefix')
 # Distribute whole original16-row chunks, preserving members/order within every batch.
 pending=requests[original_count:];chunks=[pending[i:i+16] for i in range(0,len(pending),16)];shards=[[] for _ in range(8)]
 for i,chunk in enumerate(chunks):shards[i%8].extend(chunk)
 assert sum(map(len,shards))==len(pending) and len({x['cache_key'] for shard in shards for x in shard})==len(pending)
 event('parallel_generation_started',original_prefix_records=original_count,remaining_records=len(pending),shard_counts=list(map(len,shards)),gpu_count=8,original_parameters_unchanged=True)
 for gpu,reqs in enumerate(shards):
  if not reqs:continue
  folder=transition/f'shard_{gpu}';folder.mkdir(exist_ok=True);m=dict(manifest);m.update(sample_count=len(reqs),sample_ids=[x['sample_id'] for x in reqs],request_keys=[x['cache_key'] for x in reqs],panel_identity=digest([x['sample_id'] for x in reqs]),requests_sha256=digest(reqs),execution_shard=gpu,parent_manifest_sha256=digest(manifest))
  write_json(folder/'manifest.json',m);(folder/'generation_requests.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in reqs));log=(folder/'worker.log').open('a')
  p=subprocess.Popen([sys.executable,'scripts/parallel_eval_worker.py','--manifest',str(folder/'manifest.json'),'--gpu',str(gpu)],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);workers.append((p,log))
 write_json(transition/'worker_pids.json',{'controller':os.getpid(),'workers':[p.pid for p,_ in workers]})
 until=min(deadline-120,time.time()+1800);last=-1
 while any(p.poll() is None for p,_ in workers):
  guard();total=original_count+sum(count(transition/f'shard_{gpu}/generations.jsonl') for gpu in range(8))
  if total!=last:
   progress={'evaluation_target':target,'new_records':total,'total_requested':3364,'execution':'eight_gpu_data_parallel','original_prefix_reused':original_count};append_jsonl(base/'paper_test_generate.log',progress);print(json.dumps(progress),flush=True);last=total
  if time.time()>until:raise RuntimeError('Parallel generation time guard reached')
  failed=[p.pid for p,_ in workers if p.poll() not in (None,0)]
  if failed:raise RuntimeError('Parallel worker failed: '+str(failed))
  time.sleep(5)
 assert all(p.returncode==0 for p,_ in workers)
 merged={x['cache_key']:x for x in prefix};no_repeat=runtime[:prefix_generated]
 for gpu,reqs in enumerate(shards):
  if not reqs:continue
  folder=transition/f'shard_{gpu}';part=read_jsonl(folder/'generations.jsonl');assert len(part)==len(reqs)
  assert {x['cache_key'] for x in part}=={x['cache_key'] for x in reqs}
  for row in part:assert row['cache_key'] not in merged;merged[row['cache_key']]=row
  marks=read_jsonl(folder/'no_repeat_runtime.jsonl');assert len(marks)==sum(x.get('status')=='generated' for x in part);no_repeat.extend(marks)
 ordered=[merged[q['cache_key']] for q in requests];assert len(ordered)==3364 and len(no_repeat)==sum(x.get('status')=='generated' for x in ordered) and all(x['ngram']==4 for x in no_repeat)
 for row,q in zip(ordered,requests):
  assert all(row[k]==v for k,v in q.items()) and row['model_identity']==manifest['model_identity'] and row['checkpoint_step']==175
  if row.get('status')=='generated':
   assert hashlib.sha256(row['raw_generation'].encode()).hexdigest()==row['generation_sha256']
   assert row['parsed']==native_response(row['raw_generation'],Path('/workspace/verl/recipe/humanlm/reward_function.py'))
  else:assert row.get('technical_failure') is True and row.get('status')=='input_too_long'
 blob=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in ordered).encode();marks=''.join(json.dumps(x)+'\n' for x in no_repeat).encode()
 for folder in (out,live):
  for name,value in [('generations.jsonl',blob),('no_repeat_runtime.jsonl',marks)]:
   tmp=folder/(name+'.parallel-tmp');tmp.write_bytes(value);os.replace(tmp,folder/name)
 result={'target':target,'records':3364,'requested':3364,'gpu_count':8,'no_api_calls_from_gpu':True,'original_prefix_records':original_count,'new_disjoint_records':len(pending),'execution':'eight single-GPU data-parallel shards preserving16-row batches','parent_manifest_sha256':digest(manifest),'already_generated_rows_resampled':0}
 for folder in (out,live):write_json(folder/'generation_result.json',result)
 write_json(out/'remote_generation_result.json',result);write_json(transition/'validated_merge.json',result)
 event('evaluation_finished',mode='generate',records=3364)
 guard(60);event('evaluation_started',mode='score')
 with (base/'paper_test_score.log').open('a') as log:
  p=subprocess.run([sys.executable,'scripts/run_joint_evaluation.py','--config','configs/runpod/opinion_joint.json','--compute-backend','runpod','--target',target,'--execute','--judge-backend','anthropic','--score'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
 if p.returncode:raise RuntimeError('Paper scoring failed; inspect retained score log/cache')
 event('evaluation_finished',mode='score')
 targets=[f'checkpoint_{n}' for n in cfg['comparison_steps']]+['paper_test'];write_json(base/'all_evaluation_results.json',[{'target':t,'summary':read_json(base/'evaluations'/t/'summary.anthropic.json')} for t in targets]);event('all_authorized_evaluations_finished')
except BaseException as e:
 stop_workers();event('parallel_stage_failed',error_type=type(e).__name__,message=str(e));raise
finally:
 for p,log in workers:log.close()
