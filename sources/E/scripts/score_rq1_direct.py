"""Score fixed-panel direct states using pinned official scalar rubric. Explicit stage authorization required."""
import argparse,datetime,fcntl,hashlib,json,os,sys,threading,time,uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'evaluation')]
from humanlm_project.io import read_json,write_json,append_jsonl,digest
from humanlm_project.credentials import project_environment
from humanlm_project.protocol import STATES,judge_prompt
from humanlm_project.official_judge import group
from joint_runtime import read_jsonl
from anthropic_transport import complete
OUT=ROOT/'artifacts/rq1-direct-v1';BASE=ROOT/'artifacts/runpod-bootstrap';RUN=Path('/workspace/humanlm-cache/runs/opinion-joint-276-runpod-20261128')
def usd(p):
 return sum(e['actual_usd'] if e.get('actual_usd') is not None else e['reserved_usd'] for e in read_json(p).get('entries',[])) if p.exists() else 0
def total_cost():
 return 55+max(0,time.time()-datetime.datetime.fromisoformat('2026-11-28T19:20:00+00:00').timestamp())/3600*17.72+usd(RUN/'api_budget.json')+usd(BASE/'evaluation_gpu_budget.json')+sum(usd(p) for p in (BASE/'evaluations').glob('*/api_budget.json'))+usd(OUT/'scoring/api_budget.json')
def protocol():
 return {'scope':'rq1-direct-v1-scoring','generation_protocol_sha256':digest(read_json(OUT/'protocol.json')),'judge':read_json(ROOT/'configs/training_judges.json')['evaluation'],'rubric_sha256':hashlib.sha256((ROOT/'src/humanlm_project/assets/state_reward.txt').read_bytes()).hexdigest(),'native_extractor':'official_judge.group(raw,1); same pinned extract_json and scalar checks as training','max_paid_attempts':5,'reference_used_only_by_judge':True,'empty_candidate':'official zero; no exact-reference fast path for direct states','missing_technical_score':'null, never zero'}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');ap.add_argument('--authorization',type=Path,default=OUT/'scoring.authorization.json');a=ap.parse_args()
 proto=protocol();write_json(OUT/'scoring.protocol.json',proto)
 if not a.execute:
  print(json.dumps({'ready':True,'targets':len(read_json(OUT/'workers.json')['workers']),'maximum_jobs':24000,'protocol_sha256':digest(proto),'existing_total_upper_usd':total_cost(),'proposed_stage_api_cap_usd':150,'expected_api_usd':[100,125],'new_judge_calls':0}));return
 auth=read_json(a.authorization)
 assert auth.get('approved') is True and auth['scope']=='rq1-direct-v1-scoring' and auth['protocol_sha256']==digest(proto)
 assert 0<auth['api_cap_usd']<=150 and 450<=auth['total_cap_usd']<=550
 deadline=read_json(OUT/'protocol.json')['deadline_unix'];assert time.time()<deadline-120
 panel={s['sample_id']:s for s in read_json(ROOT/'data/validation_panel_500.json')};assert len(panel)==500
 dest=OUT/'scoring';dest.mkdir(exist_ok=True)
 lock=(dest/'writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 env=project_environment(ROOT,required=('ANTHROPIC_API_KEY',));os.environ.update(env)
 os.environ.update(HUMANLM_RUN_DIR=str(dest),HUMANLM_API_CAP=str(auth['api_cap_usd']),HUMANLM_API_MAX_REQUESTS='120000',HUMANLM_API_RATE_STATE=str(BASE/'evaluation_api_rate_state.json'),HUMANLM_EVALUATION_RPM='480',HUMANLM_EVALUATION_DEADLINE_UNIX=str(deadline))
 manifests={};expected_by_target={}
 workers=read_json(OUT/'workers.json')['workers'];targets=[w['target'] for w in workers]
 for worker in workers:
  d=OUT/worker['target'];manifest=read_json(d/'manifest.json');reqs=read_jsonl(d/'generation_requests.jsonl');assert digest(reqs)==manifest['requests_sha256'];manifests[worker['target']]=manifest;expected_by_target[worker['target']]={x['cache_key']:x for x in reqs}
 cached={x['score_key']:x for x in read_jsonl(dest/'scores.jsonl')};attempts=read_jsonl(dest/'attempts.jsonl');prior={}
 finished={x['attempt_id']:x for x in attempts if x.get('status')=='finished'}
 for row in attempts:
  if row.get('status')=='started':prior.setdefault(row['score_key'],[]).append(finished.get(row['attempt_id'],{'paid':True,'status':'ambiguous_started'}))
 abort=threading.Event();judge=proto['judge']
 def do(item):
  target,g=item
  if abort.is_set():return
  if g['status']!='generated':return {'status':'technical_generation_missing','target':target,'sample_id':g['sample_id'],'task':g['task']}
  candidate=g['parsed']['value'];sample=panel[g['sample_id']];prompt=judge_prompt(sample,g['task'],candidate)
  key=digest({'generation_key':g['cache_key'],'generation_sha256':g['generation_sha256'],'prompt':prompt,'scoring_protocol':digest(proto),'model_identity':g['model_identity']})
  if key in cached:return cached[key]
  record={'score_key':key,'target':target,'sample_id':g['sample_id'],'user_id':sample['user_id'],'post_id':sample['post_id'],'task':g['task'],'model_identity':g['model_identity'],'generation_key':g['cache_key'],'generation_sha256':g['generation_sha256'],'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'protocol_sha256':digest(proto)}
  if not candidate:
   result={**record,'score':0.,'status':'ok','origin':'official_empty_state_fast_path'};append_jsonl(dest/'scores.jsonl',result);return result
  paid=sum(x.get('paid',True) for x in prior.get(key,[]));transport=len(prior.get(key,[]))
  while paid<5 and transport<15 and not abort.is_set():
   if total_cost()+5>=auth['total_cap_usd'] or time.time()>deadline-120:abort.set();raise RuntimeError('RQ1 original clock/aggregate budget guard closed; preserve outputs')
   transport+=1;attempt=uuid.uuid4().hex;append_jsonl(dest/'attempts.jsonl',{**record,'attempt_id':attempt,'status':'started','transport_attempt':transport,'paid_attempt':paid+1})
   try:
    raw=complete(prompt,judge,g['task']);value=group(raw,1)[0]['score']
    result={**record,'score':value,'status':'ok','origin':'official_judge','raw_output':raw};append_jsonl(dest/'scores.jsonl',result);append_jsonl(dest/'attempts.jsonl',{'score_key':key,'attempt_id':attempt,'status':'finished','paid':True,'accepted':True});return result
   except Exception as exc:
    limited=type(exc).__name__=='RateLimitRejected';append_jsonl(dest/'attempts.jsonl',{**record,'attempt_id':attempt,'status':'finished','paid':not limited,'error_type':type(exc).__name__});append_jsonl(dest/'failures.jsonl',{**record,'attempt_id':attempt,'error_type':type(exc).__name__,'paid':not limited})
    if type(exc).__name__ in ('BudgetExceeded','GatewayAccessError'):abort.set();raise
    if not limited:paid+=1;time.sleep(1)
  return {**record,'status':'missing','score':None}
 processed=set();done=0
 try:
  with ThreadPoolExecutor(max_workers=32) as pool:
   while True:
    pending=[];all_complete=True
    for worker in workers:
     target=worker['target'];d=OUT/target;rows=read_jsonl(d/'generations.jsonl');assert len({g['cache_key'] for g in rows})==len(rows)
     complete_flag=(d/'generation_result.json').exists();all_complete=all_complete and complete_flag
     if complete_flag:assert len(rows)==3000
     elif not Path(f"/proc/{worker['pid']}").exists():raise RuntimeError('Incomplete generation worker exited: '+target)
     for g in rows:
      identity=(target,g['cache_key'])
      if identity in processed:continue
      request=expected_by_target[target][g['cache_key']];assert all(g.get(k)==v for k,v in request.items())
      if g['status']=='generated':assert hashlib.sha256(g['raw_generation'].encode()).hexdigest()==g['generation_sha256']
      pending.append((target,g))
    if not pending:
     if all_complete:break
     if time.time()>deadline-120 or total_cost()+5>=auth['total_cap_usd']:raise RuntimeError('Aggregate time/cost guard while awaiting generation')
     time.sleep(3);continue
    # Bound in-flight work and revisit other checkpoints between chunks.
    chosen=pending[:256]
    for item,result in zip(chosen,pool.map(do,chosen)):
     if abort.is_set():raise RuntimeError('RQ1 score guard aborted')
     processed.add((item[0],item[1]['cache_key']));done+=1
     if result and result.get('status')!='ok':append_jsonl(dest/'missing.jsonl',result)
     if done%100==0:print(json.dumps({'done':done,'requested':24000,'estimated_total_upper_usd':total_cost()}),flush=True)
 finally:
  rows=read_jsonl(dest/'scores.jsonl');summary={}
  for target in targets:
   summary[target]={}
   for task in STATES:
    values=[x['score'] for x in rows if x['target']==target and x['task']==task and x['status']=='ok'];summary[target][task]={'mean':sum(values)/len(values) if values else None,'count':len(values),'missing':500-len(values)}
  write_json(dest/'summary.json',{'source':'direct_state_consistency','targets':summary,'api_usd':usd(dest/'api_budget.json'),'estimated_total_upper_usd':total_cost()})
if __name__=='__main__':main()
