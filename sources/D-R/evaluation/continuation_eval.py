"""Fixed-protocol continuation evaluation bundles; Pod-only data and CPU judging."""
import hashlib,json,os,sys,time,threading,uuid
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'evaluation')]
from humanlm_project.io import read_json,write_json,append_jsonl,digest
from humanlm_project.protocol import STATES,CHAT_TEMPLATE,messages_for,judge_prompt
from humanlm_project.inference import requests_for
from humanlm_project.official_judge import evaluation as parse_response,group
from joint_runtime import read_jsonl
from jinja2 import Environment
def prepare(cfg,step,test=False):
 run=Path('/workspace/humanlm-cache/runs')/cfg['run_id'];assert step in cfg['comparison_steps'];assert not test or step==550
 verification=read_json(run/f'export_verification_step_{step}.json');assert verification['status']=='passed'
 if test:
  assert int((run/'latest_checkpointed_iteration.txt').read_text())>=550
  samples=read_json(ROOT/'artifacts/runpod-bootstrap/evaluations/paper_test/samples.json');assert len(samples)==3364
 else:
  samples=read_json(ROOT/'data/validation_panel_500.json');assert len(samples)==500 and digest(samples)==cfg['validation_panel_sha256']
 target=('test_' if test else 'validation_')+str(step);out=run/'evaluations'/target;out.mkdir(parents=True,exist_ok=True);write_json(out/'samples.json',samples)
 model={'kind':'export','step':step,'path':str(run/f'export_step_{step}'),'verification_sha256':digest(verification)};mid=digest({'model':model,'config':digest(cfg)})
 dec={'temperature':.4,'top_p':1.,'top_k':-1,'n':1,'max_new_tokens':1024,'seed':0,'no_repeat_ngram_size':4}
 clock=read_json(run/'stage_clock.json');deadline=clock['first_execution_unix']+cfg['wall_clock_limit_hours']*3600
 proto={'name':'continuation_rq1_v1','parent_config':digest(cfg),'split':'test' if test else 'val500','panel_sha256':digest(samples),'decoding':dec,'thinking':'response only','states':list(STATES),'judge':read_json(ROOT/'configs/training_judges.json')['evaluation'],'direct_rubric':'official scalar state_reward, single candidate; native parser','response_rubric':'paper_native' if test else 'official Blog response+six reflected states','max_paid_attempts':5}
 write_json(out/'protocol.json',proto)
 gc={'temperature':.4,'top_p':1.,'top_k':-1,'response_max_new_tokens':1024,'state_max_new_tokens':1024,'no_repeat_ngram_size':4,'seed':0,'max_prompt_tokens':5120}
 rr=requests_for(samples,{'model':{'repository':'continuation/'+cfg['run_id'],'revision':mid},'generation':gc},tasks=['response'])
 if test:
  from paper_native import align_requests
  rr=align_requests(rr,samples)
 common=[]
 for q in rr:common.append({'sample_id':q['sample_id'],'row_hash':q['row_hash'],'task':'response','prompt':q['prompt']})
 template=Environment().from_string(CHAT_TEMPLATE)
 for task in STATES:
  for sample in samples:
   prompt=template.render(messages=messages_for(sample,task),tools=[],add_generation_prompt=True,speak_as='HUMAN',enable_thinking=False);common.append({'sample_id':sample['sample_id'],'row_hash':sample['row_hash'],'task':task,'prompt':prompt})
 rows=[]
 by_id={s['sample_id']:s for s in samples}
 for q in common:
  sample=by_id[q['sample_id']];z={**q,'user_id':sample['user_id'],'post_id':sample['post_id'],'model_identity':mid,'protocol_hash':digest(proto)};z['cache_key']=digest(z);rows.append(z)
 manifest={'target':target,'step':step,'test':test,'model':model,'model_identity':mid,'protocol':proto,'decoding':dec,'request_count':len(rows),'sample_count':len(samples),'requests_sha256':digest(rows),'samples_file':str(out/'samples.json'),'deadline_unix':deadline,'api_cap_usd':170 if test else 25}
 if (out/'manifest.json').exists():assert read_json(out/'manifest.json')==manifest
 write_json(out/'manifest.json',manifest);(out/'generation_requests.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows));return out

def score(manifest_path,workers=32):
 from anthropic_transport import complete
 from humanlm_project.credentials import load_project_env
 load_project_env(ROOT,required=('ANTHROPIC_API_KEY',));p=Path(manifest_path);out=p.parent;m=read_json(p);proto=m['protocol'];judge=proto['judge'];samples={s['sample_id']:s for s in read_json(m['samples_file'])}
 os.environ.update(HUMANLM_RUN_DIR=str(out),HUMANLM_API_CAP=str(m['api_cap_usd']),HUMANLM_API_MAX_REQUESTS=str(m['sample_count']*8*5),HUMANLM_API_RATE_STATE=str(ROOT/'artifacts/runpod-bootstrap/evaluation_api_rate_state.json'),HUMANLM_EVALUATION_RPM='600',HUMANLM_EVALUATION_DEADLINE_UNIX=str(m['deadline_unix']))
 import fcntl
 lock=(out/'score.writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 requests={q['cache_key']:q for q in read_jsonl(out/'generation_requests.jsonl')};gens=read_jsonl(out/'generations.jsonl');assert len(gens)==m['request_count'] and len({g['cache_key'] for g in gens})==len(gens)
 accepted={z['score_key']:z for z in read_jsonl(out/'scores.jsonl')};history=read_jsonl(out/'score_attempts.jsonl');finished={z['attempt_id']:z for z in history if z.get('status')=='finished'};prior={}
 for z in history:
  if z.get('status')=='started':prior.setdefault(z['score_key'],[]).append(finished.get(z['attempt_id'],{'paid':True}))
 recovered={}
 ledger=read_json(out/'api_budget.json') if (out/'api_budget.json').exists() else {'entries':[]};order={z['key']:z['time'] for z in ledger['entries']}
 for entry in sorted(read_jsonl(out/'judge_metrics.jsonl'),key=lambda z:order.get(z['attempt_id'],float('inf'))):
  if '|' not in entry.get('task',''):continue
  key=entry['task'].split('|',1)[1];rawfile=out/'judge_raw'/(entry['attempt_id']+'.json')
  if not rawfile.exists():continue
  response=read_json(rawfile).get('response',{})
  if response.get('model')!='claude-haiku-4-5-20251001' or response.get('stop_reason')!='end_turn':continue
  recovered.setdefault(key,[]).append(''.join(z.get('text','') for z in response['content'] if z['type']=='text'))
 jobs=[]
 for g in gens:
  assert all(g.get(k)==v for k,v in requests[g['cache_key']].items())
  if g['status']=='generated':assert hashlib.sha256(g['raw_generation'].encode()).hexdigest()==g['generation_sha256']
  for metric in (['response','response_states'] if g['task']=='response' else ['direct_'+g['task']]):jobs.append((g,metric))
 aborted=threading.Event()
 def do(job):
  if aborted.is_set():raise RuntimeError('Stop after access/budget failure')
  g,metric=job;sample=samples[g['sample_id']];candidate=g.get('parsed',{}).get('value');key=digest({'generation_key':g['cache_key'],'generation_sha256':g.get('generation_sha256'),'metric':metric,'judge':judge,'protocol':digest(proto)})
  base={'score_key':key,'sample_id':g['sample_id'],'user_id':sample['user_id'],'post_id':sample['post_id'],'generation_key':g['cache_key'],'model_identity':m['model_identity'],'generation_sha256':g.get('generation_sha256'),'target':m['target'],'step':m['step'],'metric':metric,'task':g['task'],'judge_sha256':digest(judge),'protocol_hash':digest(proto)}
  if key in accepted:return accepted[key]
  def save(scores,origin,raw=None):
   z={**base,'status':'ok','scores':scores,'origin':origin}
   if raw is not None:z['raw_output']=raw
   append_jsonl(out/'scores.jsonl',z);return z
  if g['status']!='generated':z={**base,'status':'missing','reason':'technical_generation_failure'};append_jsonl(out/'missing.jsonl',z);return z
  names=list(STATES) if metric=='response_states' else [g['task']]
  if not candidate:return save({k:0. for k in names},'official_empty_fast_path')
  if g['task']=='response' and candidate.strip()==sample['completion'].strip():return save({k:1. for k in names},'official_exact_response_fast_path')
  if metric.startswith('direct_'):prompt=judge_prompt(sample,g['task'],candidate)
  elif m['test']:
   from paper_native import scoring_prompt
   prompt=scoring_prompt(sample,metric,candidate)
  else:prompt=judge_prompt(sample,metric,candidate)
  for raw in recovered.get(key,[]):
   try:values={g['task']:group(raw,1)[0]['score']} if metric.startswith('direct_') else parse_response(raw,metric,STATES)
   except Exception:continue
   return save(values,'first_officially_valid_paid_raw_replay',raw)
  paid=sum(x.get('paid',True) for x in prior.get(key,[]));transport=len(prior.get(key,[]))
  while paid<5 and transport<15:
   if aborted.is_set():raise RuntimeError('Scoring aborted')
   transport+=1;aid=uuid.uuid4().hex;append_jsonl(out/'score_attempts.jsonl',{**base,'attempt_id':aid,'status':'started','attempt':transport,'paid_attempt':paid+1})
   try:
    raw=complete(prompt,judge,metric+'|'+key);values={g['task']:group(raw,1)[0]['score']} if metric.startswith('direct_') else parse_response(raw,metric,STATES)
    z=save(values,'official_judge',raw);append_jsonl(out/'score_attempts.jsonl',{'score_key':key,'attempt_id':aid,'status':'finished','paid':True});return z
   except Exception as exc:
    limited=type(exc).__name__=='RateLimitRejected';append_jsonl(out/'score_attempts.jsonl',{**base,'attempt_id':aid,'status':'finished','paid':not limited,'error_type':type(exc).__name__});append_jsonl(out/'score_failures.jsonl',{**base,'attempt_id':aid,'error_type':type(exc).__name__})
    if type(exc).__name__ in ('BudgetExceeded','GatewayAccessError'):aborted.set();raise
    if not limited:paid+=1;time.sleep(1)
  z={**base,'status':'missing','reason':'official_retry_limit'};append_jsonl(out/'missing.jsonl',z);return z
 with ThreadPoolExecutor(max_workers=workers) as pool:
  for i,z in enumerate(pool.map(do,jobs)):
   if i%100==0:print(json.dumps({'target':m['target'],'judge_jobs_done':i+1,'requested':len(jobs)}),flush=True)
 write_json(out/'score_complete.json',{'processed':len(jobs),'accepted':len(read_jsonl(out/'scores.jsonl')),'missing':len(read_jsonl(out/'missing.jsonl'))});return summarize(p)

def summarize(manifest_path):
 import csv
 p=Path(manifest_path);out=p.parent;m=read_json(p);samples=read_json(m['samples_file']);ids={q['sample_id'] for q in read_jsonl(out/'generation_requests.jsonl')};samples=[s for s in samples if s['sample_id'] in ids]
 names=['response_alignment',*['response_state_'+s for s in STATES],*['direct_state_'+s for s in STATES]];by_id={s['sample_id']:{'sample_id':s['sample_id'],'user_id':s['user_id'],'post_id':s['post_id'],'step':m['step'],**{k:None for k in names}} for s in samples};seen=set()
 for z in read_jsonl(out/'scores.jsonl'):
  if z['score_key'] in seen:continue
  if z['model_identity']!=m['model_identity'] or z.get('protocol_hash')!=digest(m['protocol']):raise RuntimeError('Stale score identity')
  seen.add(z['score_key']);row=by_id[z['sample_id']]
  for state,value in z['scores'].items():
   name='direct_state_'+state if z['metric'].startswith('direct_') else 'response_state_'+state if z['metric']=='response_states' else 'response_alignment';row[name]=value
 result={'target':m['target'],'step':m['step'],'samples':len(samples),'model_identity':m['model_identity'],'protocol_hash':digest(m['protocol']),'metrics':{k:{'mean':sum(v[k] for v in by_id.values() if v[k] is not None)/sum(v[k] is not None for v in by_id.values()) if any(v[k] is not None for v in by_id.values()) else None,'count':sum(v[k] is not None for v in by_id.values()),'missing':sum(v[k] is None for v in by_id.values())} for k in names},'response_reflected_and_direct_states_are_separate':True}
 write_json(out/'summary.json',result)
 with (out/'scores.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(next(iter(by_id.values()))));w.writeheader();w.writerows(by_id.values())
 return result
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--score-manifest',required=True);ap.add_argument('--workers',type=int,default=32);a=ap.parse_args();print(json.dumps(score(a.score_manifest,a.workers)),flush=True)
