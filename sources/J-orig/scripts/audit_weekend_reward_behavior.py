"""Offline closed/open training-reward audit. No model/Judge calls, all payloads on Pod."""
import pathlib,json,time,statistics,collections,bisect,re,math,traceback,sys
C=pathlib.Path('/workspace/jcn-control');sys.path.insert(0,str(C))
from jcn_common import setup,DATA,R
setup()
from humanlm_project.io import read_json,write_json
from humanlm_project.training_reward import parse_group
OUT=DATA/'analysis/reward-behavior';OUT.mkdir(parents=True,exist_ok=True)
write_json(OUT/'status.json',{'phase':'fetching_existing_closed_training_history','unix_time':time.time(),'new_Judge_calls':0})
def rows(p):
 if not p.exists():return []
 out=[]
 for s in p.read_text().splitlines():
  try:out.append(json.loads(s))
  except json.JSONDecodeError:pass
 return out
old=rows(DATA/'historical-reference/training_history.jsonl');old_source='cached_minimal_history';fetch_errors=[]
try:
 import wandb,os
 api=wandb.Api(timeout=25);runid='opinion-joint-276-runpod-20261128';wr=None
 try:wr=api.run('r92chen-tredence/cs329h-humanlm/'+runid)
 except Exception as exc:
  fetch_errors.append(type(exc).__name__)
  for candidate in api.runs('r92chen-tredence/cs329h-humanlm',per_page=100):
   if runid in str(candidate.name) or runid in str(candidate.id):wr=candidate;break
 if wr is not None:
  rr=list(wr.scan_history(page_size=500));(OUT/'old_wandb_full_history.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rr));valid=[x for x in rr if isinstance(x.get('actor/pg_loss'),(int,float))]
  if len(valid)>=len(old):old=valid;old_source='WandB/'+str(wr.id)
except Exception as exc:fetch_errors.append(type(exc).__name__+': '+str(exc)[:160])
write_json(OUT/'status.json',{'phase':'matching_steps_and_parsing_existing_training_groups','unix_time':time.time(),'closed_source':old_source,'closed_rows':len(old),'new_Judge_calls':0})
run=pathlib.Path('/workspace/humanlm-cache/research/runs/research-jfix276-cerebras-20261203-r1');raw_history=rows(run/'train_metrics.jsonl');identity=read_json(run/'active_invocation.json');resume_started=identity['started_unix'];parent150=[x['unix_time'] for x in raw_history if x['global_step']==150 and x['unix_time']<resume_started];parent_end=max(parent150) if parent150 else resume_started
valid_history=[x for x in raw_history if x['global_step']<=150 or x['unix_time']>=resume_started];current={int(x['global_step']):x for x in valid_history};oldmap={int(x.get('training/global_step',x.get('_step',0))):x for x in old};matched=sorted(set(current)&set(oldmap));oldkeys=sorted({k for x in old for k in x});currentkeys=sorted({k for x in current.values() for k in x['metrics']})
health=['actor/pg_loss','actor/kl_loss','actor/grad_norm','response_length/mean','response_length/clip_ratio','actor/pg_clipfrac','actor/entropy','timing_s/step','timing_s/gen']
reward_keys=sorted({k for k in oldkeys+currentkeys if ('reward' in k or 'score' in k) and 'sample' not in k})
def phase(step):return '001-025' if step<=25 else '026-075' if step<=75 else '076-125' if step<=125 else '126-175' if step<=175 else '176-225' if step<=225 else '226-276'
def stats(v):return {'n':len(v),'mean':statistics.mean(v),'median':statistics.median(v),'min':min(v),'max':max(v)} if v else {'n':0}
matched_health={}
for ph in sorted(set(phase(s) for s in matched)):
 ss=[s for s in matched if phase(s)==ph];matched_health[ph]={}
 for k in sorted(set(health+reward_keys+[k for k in oldkeys+currentkeys if k.startswith('task/')])):
  a=[oldmap[s][k] for s in ss if isinstance(oldmap[s].get(k),(int,float)) and math.isfinite(oldmap[s][k])];b=[current[s]['metrics'][k] for s in ss if isinstance(current[s]['metrics'].get(k),(int,float)) and math.isfinite(current[s]['metrics'][k])]
  if a or b:matched_health[ph][k]={'closed':stats(a),'current':stats(b),'reward_cross_Judge_not_calibrated':k in reward_keys}
# Actual task-level rollouts retain duplicate-aware GRPO group/advantage statistics.
tasklast={}
for x in rows(run/'task_metrics.jsonl'):
 if x['global_step'] in current:tasklast[(x['global_step'],x['task'])]=x
bins=collections.defaultdict(list)
for (s,t),x in tasklast.items():bins[(phase(s),t)].append(x)
tasks=[]
for (ph,t),xx in sorted(bins.items()):
 v={'phase':ph,'task':t,'groups':sum(x['groups'] for x in xx),'rollouts':sum(x['rollouts'] for x in xx)}
 for k,w in [('zero_variance_group_rate','groups'),('mean_group_range','groups'),('positive_advantage_rate','rollouts'),('zero_reward_rate','rollouts'),('effective_reward_mean','rollouts'),('output_tokens_mean','rollouts')]:v[k]=sum(x[k]*x[w] for x in xx)/sum(x[w] for x in xx)
 tasks.append(v)
# Link successful Judge replies to committed optimizer steps by native log intervals.
ends=sorted((x['unix_time'],s) for s,x in current.items());times=[x[0] for x in ends];apirows=rows(run/'judge_metrics.jsonl');groups=[];parse_errors=[];excluded=collections.Counter()
pattern=re.compile(r'<\|The Start of Generated [^\n]+\|>\n(.*?)\n<\|The End of Generated',re.S)
for metric in apirows:
 f=run/'judge_raw'/(metric['attempt_id']+'.json')
 if not f.exists():excluded['raw_missing']+=1;continue
 stamp=f.stat().st_mtime
 if parent_end<stamp<resume_started:excluded['discarded_uncheckpointed_parent_tail']+=1;continue
 i=bisect.bisect_left(times,stamp)
 if i>=len(ends):excluded['current_uncommitted_batch']+=1;continue
 step=ends[i][1]
 try:
  d=read_json(f);match=pattern.search(d['prompt'])
  if not match:excluded['not_group_prompt']+=1;continue
  candidates=json.loads(match[1]);n=len(candidates);response=d['response'];content=response['choices'][0]['message']['content'];parsed=parse_group(content,n);scores=[x['score'] for x in parsed];words=[len(candidates[str(j+1)].split()) for j in range(n)]
  group={'step':step,'phase':phase(step),'task':metric['task'],'candidates':n,'words':words,'scores':scores,'zero_variance':max(scores)==min(scores),'raw_path':str(f),'is_byok':response.get('usage',{}).get('is_byok') is True};groups.append(group)
 except Exception as exc:parse_errors.append({'raw':str(f),'error_type':type(exc).__name__})
(OUT/'current_unique_candidate_groups.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in groups))
pairbins=collections.defaultdict(list)
for g in groups:
 for i in range(g['candidates']):
  for j in range(i):
   if g['words'][i]==g['words'][j]:continue
   dw=g['words'][i]-g['words'][j];ds=g['scores'][i]-g['scores'][j]
   if dw<0:dw=-dw;ds=-ds
   pairbins[(g['phase'],g['task'])].append((dw,ds))
length=[]
for (ph,t),pairs in sorted(pairbins.items()):
 wins=sum(s>0 for w,s in pairs);loss=sum(s<0 for w,s in pairs);ties=len(pairs)-wins-loss
 length.append({'phase':ph,'task':t,'pairs_with_different_length':len(pairs),'longer_wins':wins,'longer_loses':loss,'tied':ties,'longer_win_rate_among_non_ties':wins/(wins+loss) if wins+loss else None,'mean_reward_change_long_minus_short':statistics.mean(s for w,s in pairs),'descriptive_semantics_confounded':True})
examples=sorted((g for g in groups if g['task']=='communication' and max(g['words'])>=40),key=lambda g:max(g['words']),reverse=True)[:12]
result={'created_unix':time.time(),'old_history_source':old_source,'old_history_rows':len(old),'old_history_fetch_errors':fetch_errors,'matched_steps':matched,'old_available_reward_keys':[k for k in oldkeys if k in reward_keys],'old_group_candidate_rankings_available':False,'matched_health_and_reward_summaries':matched_health,'current_task_GRPO_signal':tasks,'current_unique_candidate_length_reward_pairs':length,'communication_long_examples_for_review':examples,'raw_group_rows':len(groups),'raw_parse_errors':parse_errors,'excluded_raw':dict(excluded),'new_model_calls':0,'new_Judge_calls':0,'limits':['Old training Judge GPT-5-mini medium; current gpt-oss-120b medium. Raw reward scales are not calibrated across Judges.','Original8GPU/current4GPU, identity mapping fixed, and source/config changes prevent attributing differences solely to Judge.','Old aggregate reward/advantage means cannot recover old within-group rankings or tie fractions.','Zero-variance reward groups have no task-reward advantage; KL can still contribute gradients.','Length association within candidates is descriptive and confounded by semantic content.','Failed parent151-158/159 rewards are excluded; current uncommitted batch excluded.']}
write_json(OUT/'results.json',result)
lines=['# Offline audit of training rewards across Judges','',f'Historical log source {old_source}. Read {len(old)} historical steps, matched {len(matched)} steps, and found {len(groups)} scored groups in completed updates for the current run. This audit makes zero new model or Judge calls.','','## Evidence and limits','','- The historical training Judge was GPT-5-mini medium. The current Judge is gpt-oss-120b medium. The historical panel used Haiku and the current panel used gpt-oss.','- Reward distributions are shown on each Judge’s scale.','- Historical per-candidate scores are missing. Batch means cannot recover the old rankings or tie rates.','- Advantage, tie and length statistics are kept by task. The KL term can still contribute a gradient in a tied group.','','## Within-group training signal','','|Stage|Task|Groups|Zero-variance groups|Rollouts with positive advantage|Mean output tokens|','|---|---|---:|---:|---:|---:|']
for x in tasks:lines.append(f'|{x["phase"]}|{x["task"]}|{x["groups"]}|{x["zero_variance_group_rate"]:.3f}|{x["positive_advantage_rate"]:.3f}|{x["output_tokens_mean"]:.1f}|')
lines+=['','## Pairwise length preference','','|Stage|Task|Pairs of different lengths|Longer wins/losses/ties|Longer wins among non-ties|','|---|---|---:|---|---:|']
for x in length:
 rate=x['longer_win_rate_among_non_ties'];lines.append(f'|{x["phase"]}|{x["task"]}|{x["pairs_with_different_length"]}|{x["longer_wins"]}/{x["longer_loses"]}/{x["tied"]}|{rate if rate is not None else "NA"}|')
lines+=['','See results.json for matched-step KL, gradient norms, policy loss, output length, rewards, and source logs. Use the separate fixed 500-example R/S/D evaluations to assess held-out performance.','']
(OUT/'REPORT_ZH.md').write_text('\n'.join(lines));write_json(OUT/'status.json',{'phase':'complete_initial_audit','unix_time':time.time(),'raw_groups':len(groups),'old_history_source':old_source,'old_group_ranking_data_still_needed':True,'new_Judge_calls':0});print(json.dumps({'output':str(OUT),'old_history_rows':len(old),'groups':len(groups),'new_Judge_calls':0}),flush=True)
