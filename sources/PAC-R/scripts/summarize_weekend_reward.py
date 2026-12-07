"""Rebuild reward comparison from cached Pod records. No network/model/Judge calls."""
import json,pathlib,collections,time,statistics
ROOT=pathlib.Path('/workspace/humanlm-cache/research')
OUT=ROOT/'jcn-20261203/analysis/reward-behavior'
RUN=ROOT/'runs/research-jfix276-cerebras-20261203-r1'
def read(p): return json.loads(p.read_text())
def rows(p):
 out=[]
 for line in p.read_text().splitlines():
  try: out.append(json.loads(line))
  except json.JSONDecodeError: pass
 return out
def save(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
inv=read(RUN/'active_invocation.json')
resume=int(pathlib.Path(inv['resume']).name.rsplit('_',1)[-1]) if inv.get('resume') else 0
current={int(x['global_step']):x for x in rows(RUN/'train_metrics.jsonl') if not resume or int(x['global_step'])<=resume or x['unix_time']>=inv['started_unix']}
old={int(x.get('training/global_step',x.get('_step',0))):x for x in rows(OUT/'old_wandb_full_history.jsonl') if isinstance(x.get('actor/pg_loss'),(int,float))}
matched=set(old)&set(current)
task={(int(x['global_step']),x['task']):x for x in rows(RUN/'task_metrics.jsonl') if int(x['global_step']) in matched}
phases=[(1,25),(26,75),(76,125),(126,175),(176,225),(226,276)]
tasks=['response','communication','stance','emotion','belief','value','goal']
table=[]
for lo,hi in phases:
 for t in tasks:
  pairs=[(old[s],v) for (s,k),v in task.items() if k==t and lo<=s<=hi and old[s].get('task/'+t+'/groups',0)>0]
  if not pairs:continue
  x={'range':[lo,hi],'task':t,'matched_steps':len(pairs)}
  for name,index in [('closed',0),('current',1)]:
   def get(v,k): return v.get('task/'+t+'/'+k) if index==0 else v.get(k)
   vv=[p[index] for p in pairs]; n=sum(get(v,'groups') for v in vv)
   x[name]={'groups':n}
   for metric in ['zero_variance_group_rate','mean_group_range','zero_reward_rate','effective_reward_mean','output_tokens_mean','positive_advantage_rate']:
    weight='rollouts' if metric in ['zero_reward_rate','effective_reward_mean','output_tokens_mean','positive_advantage_rate'] else 'groups'
    valid=[v for v in vv if isinstance(get(v,metric),(int,float))]
    den=sum(get(v,weight) or 0 for v in valid)
    x[name][metric]=sum(get(v,metric)*(get(v,weight) or 0) for v in valid)/den if den else None
   x[name]['tie_rate']=x[name]['zero_variance_group_rate']
   x[name]['active_reward_groups']=n*(1-x[name]['tie_rate'])
  table.append(x)
save(OUT/'matched_task_group_signal.json',table)
duplicate=read(OUT/'current_duplicate_vs_judge_ties.json')
consistency=read(OUT/'raw_to_native_group_signal_consistency.json')
diag=read(OUT/'original-judge-controlled32/summary.json')
diagrows=rows(OUT/'original-judge-controlled32/judge_metrics.jsonl')
diagcost=sum(x.get('actual_usd',0) or 0 for x in diagrows)
detail=rows(OUT/'current_unique_candidate_groups.jsonl')
base=read(OUT/'results.json')
base['limits']=[s for s in base['limits'] if 'tie fractions' not in s]
base['limits'].append('Old task-level tie fractions and group ranges are available in full cached W&B history; old individual candidate score arrays remain unavailable.')
base['matched_task_group_signal']=table
base['same_candidate_original_judge_diagnostic']=diag
save(OUT/'results.json',base)
# No paid diagnostic is reissued when this report is regenerated.
result={'created_unix':time.time(),'latest_current_step':max(current),'matched_training_steps':len(matched),
 'old_run':'opinion-joint-276-runpod-20261128','same_candidate_diagnostic':diag,
 'diagnostic_actual_api_usd':diagcost,'diagnostic_requests':len(diagrows),
 'matched_task_group_signal':table,'duplicate_vs_tie':duplicate,
 'raw_native_consistency':consistency,'new_model_calls':0,'new_Judge_calls':0,
 'raw_audit_is_cached_snapshot':True}
save(OUT/'detailed_comparison.json',result)
lines=['# Training reward comparison across Judges','','Built offline from cached logs and the completed 32-group audit. The original candidates and analysis remain on the pod.','',
 '## Summary','',
 'Within-group reward discrimination declined. Model, decoding schema, training trajectory, identity handling and GPU count all changed, so this comparison does not isolate the cause of the smaller R gain.',
 'The old run used GPT-5-mini medium for training and Haiku on the panel. The current run used gpt-oss-120b medium on Cerebras for training and initially used Crusoe on the panel. Absolute scores are specific to each Judge.','',
 '## Within-group signals at matched steps by task','',
 'We use steps recorded in both runs and weight by group count, retaining the valid segment after resume. Candidates may differ between runs.','',
 '|Steps|Task|Old/new groups|Old tie rate|New tie rate|Old/new non-tied groups|',
 '|---|---|---:|---:|---:|---:|']
for x in table:
 a,b=x['closed'],x['current']
 lines.append(f"|{x['range'][0]}–{x['range'][1]}|{x['task']}|{a['groups']}/{b['groups']}|{a['tie_rate']:.1%}|{b['tie_rate']:.1%}|{a['active_reward_groups']:.0f}/{b['active_reward_groups']:.0f}|")
lines+=['','A four-way tie gives zero standardized task advantage. The KL term can still contribute gradients. With within-group normalization, a change in mean or range alone does not measure gradient strength.','',
 '## Duplicate candidates','',
 '|Steps|Response groups|Groups with one distinct candidate|Groups tied despite distinct texts|',
 '|---|---:|---:|---:|']
for x in duplicate:
 if x['task']=='response':
  lines.append(f"|{x['steps']}|{x['judged_groups']}|{x['single_distinct_candidate_groups']}|{x['tied_despite_distinct_candidates']}|")
lines+=['','During steps 126–175 all 229 response groups contained distinct candidates, and 145 still tied. Outputs were archived by step submission time. Exact candidate-ID alignment was unavailable.','',
 '## Earlier Judge on the same candidates','',
 f"All 32 groups completed. We reused the gpt-oss scores and added GPT-5-mini under the earlier settings, costing USD {diagcost:.6f} excluding pod rental.",
 f"- The earlier Judge distinguished candidates in {diag['original_judge_distinguishes_gptoss_tied']} of the 16 groups tied by gpt-oss.",
 f"- The earlier Judge tied {diag['original_judge_ties_gptoss_ranked']} of the 16 groups ranked by gpt-oss.",
 f"- {diag['groups_with_opposite_nonzero_advantage_signs']} groups had a candidate with opposite nonzero advantage signs.",
 f"- Mean agreement on advantage signs, including zero, was {diag['mean_advantage_sign_agreement']:.1%}.",
 'We deliberately sampled eight groups in each early/late and tied/non-tied stratum. This does not estimate the population disagreement rate. The later Judge used a strict schema and the earlier Judge used none, so the contrast combines model and schema.','',
 '## Parsing and aggregation audit','',
 f"The cache audit covers {consistency['covered_task_batches']} task batches and {consistency['covered_groups']} groups. In {len(consistency['mismatched_batches'])} batches a group range or tie rate from raw Judge output differed from the native training log.",
 'These 33 cases warrant checking postprocessing, step alignment, retries, deduplication and candidate coverage. The high tie rate for late response tasks is visible in the raw Judge replies.','',
 '## Length and reward','',
 '|Stage|Task|Longer wins/losses/ties|Longer wins among non-ties|',
 '|---|---|---:|---:|']
for x in base['current_unique_candidate_length_reward_pairs']:
 if x['task'] in ['communication','response']:
  r=x['longer_win_rate_among_non_ties']
  lines.append(f"|{x['phase']}|{x['task']}|{x['longer_wins']}/{x['longer_loses']}/{x['tied']}|{r:.1%}|" if r is not None else f"|{x['phase']}|{x['task']}|0/0/{x['tied']}|NA|")
lines+=['','The statistics use deduplicated candidates and length is confounded by content. The audit snapshot ends before the later training records.','',
 '## Fixed-panel context','',
 'On the original Crusoe 500-example panel, step 175 changes R from .17008 to .197064, S from .2536533 to .327152, and D from .1976287 to .222102. The main user-cluster intervals for all changes exclude zero.',
 'Communication S gains .110288 [.079147, .141841] and D falls by .046800 [−.084521, −.010777]. These are nominal intervals for one run on the fixed validation panel.',
 'The aggregate gains coexist with the drop in communication D. The later checkpoints and C150 were still scheduled when this audit was written.','',
 '## Rebuild the report','',
 'On the pod, run /workspace/humanlm-env/bin/python /workspace/jcn-control/summarize-weekend-reward.py.',
 'Inputs are the earlier W&B cache, current training and task logs, raw audit JSON and the original-judge-controlled32 cache. The script works offline. Full candidate texts and scores remain in the controlled32 groups and judge_raw.','']
(OUT/'DETAILED_REPORT_ZH.md').write_text('\n'.join(lines))
p=OUT/'REPORT_ZH.md'
t=p.read_text()
t=t.replace('Historical per-candidate scores are missing. Batch means cannot recover the old rankings or tie rates.','Historical per-candidate scores are missing. The recovered W&B history gives task tie rates and group ranges. See DETAILED_REPORT_ZH.md.')
p.write_text(t if 'DETAILED_REPORT_ZH.md' in t[:250] else 'See the [detailed comparison](DETAILED_REPORT_ZH.md).\n\n'+t)
print(json.dumps({'report':str(OUT/'DETAILED_REPORT_ZH.md'),'last_step':max(current),'same_group_diagnostic':diag,'diagnostic_actual_api_usd':diagcost},ensure_ascii=True))

# Cache linked raw-rationale cases for interpretation; no scoring calls.
import hashlib
controlled=OUT/'original-judge-controlled32'
oldraw={hashlib.sha256(x['prompt'].encode()).hexdigest():x for x in (read(p) for p in (controlled/'judge_raw').glob('*.json'))}
cases=[]
for p in sorted(controlled.glob('group-*.json')):
 g=read(p)
 if g.get('status')!='ok':continue
 if not ((g['step']>=126 and g['zero_variance'] and not g['original_zero_variance']) or g.get('opposite_nonzero_advantage_signs',0)>0):continue
 a=read(pathlib.Path(g['raw_path']));b=oldraw.get(g['prompt_sha256'])
 if not b:continue
 cases.append({**g,'current_raw_content':a['response']['choices'][0]['message']['content'],'old_raw_content':b['response']['choices'][0]['message']['content']})
save(OUT/'same_candidate_rationale_cases.json',cases)
gapfile=OUT/'native_empty_zero_gap_check.json'
gap=read(gapfile) if gapfile.exists() else None
extra=['','## Follow-up on aggregation differences','']
if gap:
 extra += [f"Of the 33 discrepant batches, {gap['compatible_batches']} are consistent with native zero filling. The official path filters empty fields before scoring and restores zeros for those candidates. Those zeros are absent from the raw Judge reply. Deduplication also removes candidates, so the check does not establish exact candidate-ID alignment."]
extra += ['','## Shared-candidate case study','',
 'One response group at step 128 contains candidates of 20, 30, 33 and 20 words. The current Judge gave all four zero. The earlier Judge gave .80, .88, .70 and .73. Both identified key points about being called a mother and performing caregiving. The current Judge wanted more literal phrasing and applied a penalty of about .5 for added attacks. The earlier Judge accepted a behavioral paraphrase and penalized it less.',
 'See same_candidate_rationale_cases.json for the original rationale, both sets of scores and prompt hashes. There are no independent human ratings for this case.']
with (OUT/'DETAILED_REPORT_ZH.md').open('a') as f:f.write('\n'.join(extra)+'\n')

# C/N training-signal diagnostics: do not replace fixed-panel before/after evaluation.
cn=[]
for label,runs in [('C',['rq2-c-ossm-v1','rq2-c-ossm-cont150-v1']),('N',['rq2-n-ossm-v1'])]:
 retained={}
 for rid in runs:
  rr=ROOT/'runs'/rid;iv=read(rr/'active_invocation.json')
  rs=int(pathlib.Path(iv['resume']).name.rsplit('_',1)[-1]) if iv.get('resume') else 0
  committed={int(v['global_step']) for v in rows(rr/'train_metrics.jsonl') if not rs or int(v['global_step'])<=rs or v['unix_time']>=iv['started_unix']}
  for v in rows(rr/'task_metrics.jsonl'):
   if v['global_step'] in committed:retained[v['global_step'],v['task']]=v
 for lo,hi in [(1,25),(26,50),(51,75),(76,100),(101,125),(126,150)]:
  vv=[v for (step,task),v in retained.items() if task=='response' and lo<=step<=hi]
  if not vv:continue
  z={'run':label,'steps':[min(v['global_step'] for v in vv),max(v['global_step'] for v in vv)],'groups':sum(v['groups'] for v in vv)}
  for k,w in [('zero_variance_group_rate','groups'),('effective_reward_mean','rollouts'),('output_tokens_mean','rollouts'),('positive_advantage_rate','rollouts')]:
   z[k]=sum(v[k]*v[w] for v in vv)/sum(v[w] for v in vv)
  cn.append(z)
save(OUT/'current_CN_signal.json',cn)
extra=['','## C/N training signals at the audit date','','|Run|Observed steps|Groups|Tie rate|Rollouts with positive advantage|Mean output tokens|','|---|---|---:|---:|---:|---:|']
for z in cn:extra.append(f"|{z['run']}|{z['steps']}|{z['groups']}|{z['zero_variance_group_rate']:.1%}|{z['positive_advantage_rate']:.1%}|{z['output_tokens_mean']:.1f}|")
extra+=['','These are phase averages of training signals. Compare fixed-panel R/S scores, paired intervals and C50/N50 to assess changes. A longer C run and a 50-step N run have different update budgets.']
with (OUT/'DETAILED_REPORT_ZH.md').open('a') as f:f.write('\n'.join(extra)+'\n')

# Decompose ties already present in the successful raw JSON; no failure-to-zero inference.
raw_groups=rows(OUT/'current_unique_candidate_groups.jsonl')
tie_detail=[]
for task_name in ['response','communication']:
 for lo,hi in [(1,25),(26,75),(76,125),(126,175),(176,225)]:
  gg=[g for g in raw_groups if g['task']==task_name and lo<=g['step']<=hi]
  tt=[g for g in gg if g['zero_variance']]
  tie_detail.append({'task':task_name,'steps':[lo,hi],'raw_groups':len(gg),'ties':len(tt),'all_zero_ties':sum(max(g['scores'])==0 for g in tt),'positive_ties':sum(max(g['scores'])>0 for g in tt)})
diag_groups=[read(p) for p in controlled.glob('group-*.json') if read(p).get('status')=='ok']
score_detail={}
for name,key in [('current','scores'),('old','original_judge_scores')]:
 flat=[v for g in diag_groups for v in g[key]]
 score_detail[name]={'candidate_count':len(flat),'explicit_zero_scores':sum(v==0 for v in flat),'mean_distinct_scores_per_group':statistics.mean(len(set(g[key])) for g in diag_groups)}
save(OUT/'tie_decomposition.json',{'raw':tie_detail,'targeted32':score_detail,'limits':'Cached raw groups are a snapshot; targeted32 is not a population sample. Diagnostic includes response groups only, not six state group rejudging.','new_Judge_calls':0})
extra=['','## Explicit zero scores and ties','',
 'Of the 145 ties in raw response judgments at steps 126–175, 103 received all zeros and 42 had equal positive scores. The zeros occur in successful JSON responses.',
 'The 32 controlled groups all use response tasks. Across 128 candidates the new and old Judges returned 64 and 21 explicit zeros, with 1.78 and 2.72 distinct values per group on average. The sample is stratified and omits the six state tasks.',
 'Both zero-score saturation and positive-score ties contribute to the higher tie rate. There are no independent human labels for these groups.']
with (OUT/'DETAILED_REPORT_ZH.md').open('a') as f:f.write('\n'.join(extra)+'\n')
