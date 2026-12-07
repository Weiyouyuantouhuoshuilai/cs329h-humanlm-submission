"""Bounded same-four-candidate diagnostic: cached gpt-oss vs original GPT-5-mini."""
import pathlib,json,sys,os,time,random,hashlib,statistics,concurrent.futures,threading
C=pathlib.Path('/workspace/jcn-control');sys.path.insert(0,str(C))
from jcn_common import setup,DATA,R
setup()
from humanlm_project.io import read_json,write_json
from humanlm_project.training_reward import complete,parse_group
from humanlm_project.budget import BudgetExceeded
from humanlm_project.llm_gateway import GatewayAccessError
O=DATA/'analysis/reward-behavior/original-judge-controlled32';O.mkdir(parents=True,exist_ok=True)
cfg=read_json('/workspace/research-recovered/reference_original/configs/training_judges.json')['training']
if cfg['model']!='openai/gpt-5-mini' or cfg['reasoning_effort']!='medium':raise RuntimeError('Original Judge configuration unexpected')
allgroups=[json.loads(x) for x in (DATA/'analysis/reward-behavior/current_unique_candidate_groups.jsonl').read_text().splitlines()];selected=[];seen=set();rng=random.Random(329)
for start,end in [(1,25),(126,175)]:
 for tied in [True,False]:
  pool=[g for g in allgroups if g['task']=='response' and start<=g['step']<=end and g['candidates']==4 and g['zero_variance']==tied];rng.shuffle(pool);count=0
  for g in pool:
   raw=read_json(g['raw_path']);key=hashlib.sha256(raw['prompt'].encode()).hexdigest()
   if key in seen:continue
   seen.add(key);selected.append({**g,'prompt_sha256':key,'source_prompt':raw['prompt'],'stratum':str(start)+'-'+str(end)+('/tied' if tied else '/ranked')});count+=1
   if count==8:break
if len(selected)!=32:raise RuntimeError('Need32 distinct original four-candidate groups')
upper=sum(((len(g['source_prompt'].encode())+1024)*cfg['input_usd_per_million']+cfg['max_tokens']*cfg['output_usd_per_million'])/1e6*cfg.get('fee_buffer',1.)*2 for g in selected)
if upper>1:raise BudgetExceeded('Bounded32-group worst-case retries exceed USD1; reduce scope before requests')
a=read_json(C/'stage.json');write_json(O/'design.json',{'selected_groups':32,'strata':[g['stratum'] for g in selected],'original_judge':cfg,'worst_case_reserved_usd':upper,'subcap_usd':1,'global_cap_usd':a['total_cap_usd'],'same_prompt_candidates_reference':True,'gptoss_reused':True,'policy_generation_calls':0,'purpose':'conditional diagnostics; tie strata deliberately balanced, not representative population agreement'})
os.environ.update(HUMANLM_RUN_DIR=str(O),HUMANLM_API_LEDGER=a['ledger_path'],HUMANLM_GLOBAL_API_CAP=str(a['total_cap_usd']),HUMANLM_GLOBAL_API_MAX_REQUESTS=str(a['max_api_requests']),HUMANLM_EVALUATION_DEADLINE_UNIX=str(a['deadline_unix']),HUMANLM_API_RATE_STATE=str(O/'rate.json'),HUMANLM_API_MIN_INTERVAL_SECONDS='0.6')
write_json(O/'rate.json',{cfg.get('canonical_model',cfg['model']):{'rpm':20,'blocked_until':0,'requests':[]}})
write_json(O/'status.json',{'phase':'running_same_group_original_judge_comparison','started_unix':time.time(),'max_new_attempts':64,'worst_case_usd':upper,'global_cap_not_reset':True})
def sign(x):return 1 if x>1e-7 else -1 if x<-1e-7 else 0
def judge(g):
 key=g['prompt_sha256'];target=O/('group-'+key+'.json')
 if target.exists():return read_json(target)
 error=None
 for attempt in range(2):
  try:
   raw=complete(g['source_prompt'],cfg,'controlled_response_group|'+key);old=[x['score'] for x in parse_group(raw,4)];new=g['scores'];om=statistics.mean(old);nm=statistics.mean(new)
   result={k:v for k,v in g.items() if k!='source_prompt'};result.update(original_judge_scores=old,original_zero_variance=max(old)==min(old),old_minus_new_mean=om-nm,advantage_sign_agreement=sum(sign(x-om)==sign(y-nm) for x,y in zip(old,new))/4,opposite_nonzero_advantage_signs=sum(sign(x-om)*sign(y-nm)<0 for x,y in zip(old,new)),new_Judge_attempts=attempt+1,status='ok');write_json(target,result);return result
  except (BudgetExceeded,GatewayAccessError):raise
  except Exception as exc:error=type(exc).__name__
 result={k:v for k,v in g.items() if k!='source_prompt'};result.update(status='missing',error_type=error,new_Judge_attempts=2);write_json(target,result);return result
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(judge,selected))
ok=[g for g in results if g['status']=='ok'];tied=[g for g in ok if g['zero_variance']];ranked=[g for g in ok if not g['zero_variance']]
summary={'selected':32,'accepted':len(ok),'missing':32-len(ok),'gptoss_tied_groups':len(tied),'original_judge_distinguishes_gptoss_tied':sum(not g['original_zero_variance'] for g in tied),'gptoss_ranked_groups':len(ranked),'original_judge_ties_gptoss_ranked':sum(g['original_zero_variance'] for g in ranked),'mean_advantage_sign_agreement':statistics.mean(g['advantage_sign_agreement'] for g in ok) if ok else None,'groups_with_opposite_nonzero_advantage_signs':sum(g['opposite_nonzero_advantage_signs']>0 for g in ok),'generation_calls':0,'settings_frozen':True,'limits':['Targeted balanced tie/non-tie strata; not a representative agreement estimate.','Old/new model and original decoding recipes differ; cannot isolate model weights from structured decoding effects.','No training update or config change from these diagnostic calls.']};write_json(O/'summary.json',summary);write_json(O/'status.json',{'phase':'complete','unix_time':time.time(),**summary});print(json.dumps(summary),flush=True)