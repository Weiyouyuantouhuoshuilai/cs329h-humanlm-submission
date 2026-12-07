"""Operational glue around existing Pod/Modal evaluation and native scoring."""
import os,sys,time,json,fcntl,subprocess
from pathlib import Path
R=Path(os.environ.get('HUMANLM_RESEARCH_PROJECT','/workspace/cs329h-research-jcn-20261203'));CTL=Path(os.environ.get('HUMANLM_RESEARCH_CONTROL','/workspace/jcn-control'));DATA=Path(os.environ.get('HUMANLM_RESEARCH_DATA','/workspace/humanlm-cache/research/jcn-20261203'))
sys.path[:0]=[str(R/'src'),str(R/'runtime'),str(R/'runtime/recipe'),str(R/'evaluation')]
from humanlm_project.io import read_json,write_json,digest,read_jsonl
from humanlm_project.credentials import load_project_env

def setup():
 from humanlm_project.identity_mode import set_identity_fix
 set_identity_fix(False)
 load_project_env(R);os.environ.update(HUMANLM_COMPUTE_BACKEND='runpod',PYTHONPATH=':'.join(sys.path[:4]),PATH=str(Path(sys.executable).parent)+':'+os.environ['PATH'])
 os.environ['HUMANLM_OFFICIAL_UTILS']=str(R/'external/humanlm/humanlm/utils.py')
 from humanlm_project.identity import configure_manifest
 configure_manifest('/workspace/research-recovered/data/identity/manifest.json')

def update_auth(change):
 with (CTL/'stage.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);a=read_json(CTL/'stage.json');change(a);write_json(CTL/'stage.json',a);return a

def eval_auth(directory):
 m=read_json(Path(directory)/'manifest.json')
 def change(a):
  for kind in ['eval','score']:a['actions'][kind+'/'+m['target']]=digest(m)
  a.setdefault('evaluation_compute_ceiling_by_target',{})[m['target']]=6.
 a=update_auth(change);a['rate_state_path']=a.get('evaluation_rate_state_path',str(DATA/'shared/crusoe_evaluation_rate.json'));return a

def prepare_eval(label,model,tasks,cache=None,eligibility=None):
 from humanlm_project.research_jobs import prepare_eval as prepare
 out=DATA/'evaluations'/label
 if (out/'manifest.json').exists():return out
 a=read_json(CTL/'stage.json');job={'project_root':str(R),'identity_manifest':'/workspace/research-recovered/data/identity/manifest.json','identity_fix':False,'recipe':str(R/'external/humanlm/humanlm'),'identity_fix':False,'samples_file':str(DATA/'inputs/validation500/samples.json'),'model':model,'split':'validation','tasks':tasks,'target':label,'deadline_unix':a['deadline_unix'],'output':str(out)}
 if cache:job.update(cache)
 if eligibility:job.update(eligibility_file=str(eligibility),panel_size=500)
 prepare(job,a);return out

def generate(directory,model_receipt):
 from humanlm_project.research_cloud import production_backend,submit,collect
 out=Path(directory);m=read_json(out/'manifest.json');a=eval_auth(out)
 if (out/'generation_result.json').exists() and (out/'generations.jsonl').exists():return
 if (out/'generations.jsonl').exists():
  from humanlm_project.research_evaluation import reusable_generations
  verified=reusable_generations(read_jsonl(out/'generation_requests.jsonl'),read_jsonl(out/'generations.jsonl'))
  if len(verified)==m['request_count']:
   write_json(out/'generation_result.json',{'reused_complete_generation':True,'request_count':len(verified),'new_gpu_calls':0})
   return
 backend=production_backend(R,a,m)
 if not (out/'modal_call.json').exists():submit(out,a,backend,model_receipt=model_receipt)
 while True:
  result=collect(out,backend)
  if result.get('state')!='pending':return
  if time.time()>a['deadline_unix']:raise RuntimeError('Stage deadline; preserve remote call receipt')
  time.sleep(20)

def score(directory):
 from concurrent.futures import ThreadPoolExecutor
 import importlib.util
 legacy_transport=CTL/'research_scoring_transport.py'
 if legacy_transport.exists():
  spec=importlib.util.spec_from_file_location('humanlm_project.research_scoring_transport',legacy_transport)
  scoring=importlib.util.module_from_spec(spec);spec.loader.exec_module(scoring)
  score_existing,score_jobs=scoring.score_existing,scoring.score_jobs
 else:
  from humanlm_project.research_scoring import score_existing,score_jobs
 from humanlm_project.training_reward import complete
 from humanlm_project.judge_profile import frozen_judges
 out=Path(directory);m=read_json(out/'manifest.json');a=eval_auth(out);judge=frozen_judges(R)['evaluation']
 os.environ.update(HUMANLM_RUN_DIR=str(out),HUMANLM_API_LEDGER=a['ledger_path'],HUMANLM_GLOBAL_API_CAP=str(a['total_cap_usd']),HUMANLM_GLOBAL_API_MAX_REQUESTS=str(a['max_api_requests']),HUMANLM_API_RATE_STATE=a['rate_state_path'],HUMANLM_EVALUATION_DEADLINE_UNIX=str(a['deadline_unix']),HUMANLM_EVALUATION_RPM=str(a['evaluation_rpm']),HUMANLM_OFFICIAL_UTILS=str(R/'external/humanlm/humanlm/utils.py'))
 req=read_jsonl(out/'generation_requests.jsonl');gens=read_jsonl(out/'generations.jsonl');samples=read_json(out/'samples.json');bykey={x['cache_key']:x for x in gens}
 workers=int(a.get('evaluation_workers',8))
 if not 1<=workers<=64:raise ValueError('Bounded scoring concurrency required')
 shard_root=out/('score-shards' if workers==8 else 'score-shards-'+str(workers))
 reuse={};attempts={};errors={};raw_sources={}
 for row in read_jsonl(out/'verified_reused_scores.jsonl'):reuse[row['score_key']]=row
 migration=read_json(out/'scoring_concurrency_change.json') if (out/'scoring_concurrency_change.json').exists() else {}
 blocked_keys=set(migration.get('pre_http_blocked_score_keys',[]))
 for old_root in out.glob('score-shards*'):
  if not old_root.is_dir() or old_root==shard_root:continue
  for part in old_root.iterdir():
   if not part.is_dir():continue
   for row in read_jsonl(part/'scores.jsonl'):
    previous=reuse.get(row['score_key'])
    if previous and (previous['score_identity']!=row['score_identity'] or previous['scores']!=row['scores']):raise ValueError('Conflicting accepted score reuse')
    reuse[row['score_key']]=row
   aa=read_jsonl(part/'score_attempts.jsonl')
   last_by_key={row['score_key']:row['attempt_id'] for row in aa}
   for row in aa:
    row=dict(row)
    if row['score_key'] in blocked_keys and last_by_key[row['score_key']]==row['attempt_id']:
     row.update(paid=False,operational_note='Drained before HTTP during concurrency change')
    attempts[row['attempt_id']]=row
    raw=part/'judge_raw'/(row['attempt_id']+'.json')
    if raw.exists():raw_sources[row['attempt_id']]=raw
   for row in read_jsonl(part/'score_errors.jsonl'):errors[row['attempt_id']]=row
 def shard(i):
  qq=req[i::workers];gg=[bykey[q['cache_key']] for q in qq]
  ss=[s for s in samples if s['sample_id'] in {q['sample_id'] for q in qq}]
  sm={**m,'requests_sha256':digest(qq),'request_count':len(qq),'sample_count':len(ss),'protocol':{**m['protocol'],'panel_sha256':digest(ss)},'parent_manifest_sha256':digest(m),'score_shard':i}
  folder=shard_root/str(i);write_json(folder/'manifest.json',sm)
  if not (folder/'score_attempts.jsonl').exists():
   keys={j['score_key'] for j in score_jobs(sm,qq,gg,ss,judge)}
   selected=[v for v in attempts.values() if v['score_key'] in keys]
   (folder/'score_attempts.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in selected))
   ids={v['attempt_id'] for v in selected}
   (folder/'score_errors.jsonl').write_text(''.join(json.dumps(v)+'\n' for k,v in errors.items() if k in ids))
   for aid in ids:
    if aid in raw_sources:
     target=folder/'judge_raw'/(aid+'.json');target.parent.mkdir(exist_ok=True)
     if not target.exists():os.link(raw_sources[aid],target)
  return score_existing(sm,qq,gg,ss,judge,recipe=R/'external/humanlm/humanlm',out=folder,complete=complete,max_attempts=5,reusable_scores=list(reuse.values()))
 with ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(shard,range(workers)))
 rows=[{**x,'source_shard_manifest_sha256':x['manifest_sha256'],'manifest_sha256':digest(m)} for i in range(workers) for x in read_jsonl(shard_root/str(i)/'scores.jsonl')];jobs=score_jobs(m,req,gens,samples,judge);accepted={x['score_key']:x for x in rows};missing=[{'sample_id':j['sample']['sample_id'],'metric':j['metric'],'score_key':j['score_key']} for j in jobs if j['score_key'] not in accepted]
 (out/'scores.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows));write_json(out/'missing.json',missing)
 metrics={}
 for x in rows:
  for dim,v in x['scores'].items():metrics.setdefault(x['metric'],{}).setdefault(dim,[]).append(v)
 summary={'requested':len(jobs),'accepted':len(rows),'missing':len(missing),'manifest_sha256':digest(m),'missing_not_zero':True,'metrics':{metric:{dim:{'mean':sum(v)/len(v),'n':len(v)} for dim,v in dims.items()} for metric,dims in metrics.items()},'scoring':'existing_native_score_existing_in_'+str(workers)+'_disjoint_shards','workers':workers}
 write_json(out/'summary.json',summary);return summary

if __name__=='__main__':
 setup();mode=sys.argv[1]
 if mode=='score':print(json.dumps(score(sys.argv[2])),flush=True)