"""Audit report evidence coverage from completed run files; no model/Judge calls."""
from pathlib import Path
from collections import Counter,defaultdict
import json,math,hashlib,time,csv
R=Path('/workspace/humanlm-cache/research/rq4-j-pac7-v1');C=Path('/workspace/j-pac7-v1-control');run=R/'runs/rq4-j-pac7-q-native-v1'
arms=('stance','emotion','belief','value','goal','communication','response')
errors=[];counts=Counter();task_groups=Counter();selected=Counter();fields=Counter();fingerprint=hashlib.sha256()
def check(ok,label,step=None):
 if not ok:errors.append({'check':label,'step':step})
for step in range(1,201):
 p=run/'pac_diagnostics'/f'{step:04d}.json'
 if not p.exists():errors.append({'check':'missing_diagnostic_file','step':step});continue
 raw=p.read_bytes();fingerprint.update(str(step).encode()+raw);v=json.loads(raw);counts['diagnostic_steps']+=1
 check(set(v['tasks'])==set(arms),'seven_task_fields',step)
 check(len(v['planned_batch'])==32,'32_planned_groups',step)
 check(len(v['trajectory_rows'])==128,'128_candidate_rows',step)
 groups=defaultdict(list)
 for q in v['trajectory_rows']:
  groups[q['group_key']].append(q);counts['candidate_trajectories']+=1
  for name in ['response_tokens','raw_token_score','effective_reward','signed_advantage_mean','abs_advantage_mean','raw_words','raw_response','response_token_ids','full_response_tensor_ids','policy_response_mask','response_attention_mask','generated_token_ids']:
   if name in q:fields[name]+=1
 check(len(groups)==32 and all(len(g)==4 for g in groups.values()),'32_groups_four_candidates_each',step)
 actual=Counter((g[0]['sample_id'],g[0]['task']) for g in groups.values())
 planned=Counter((g['sample_id'],g['task']) for g in v['planned_batch'])
 check(actual==planned,'observed_sample_task_membership_matches_plan',step)
 selected.update(planned);counts['groups']+=len(groups)
 check(sum(t['planned'] for t in v['tasks'].values())==32,'planned_task_sum32',step)
 check(all(t['planned']==t['observed'] for t in v['tasks'].values()),'observed_task_counts_match',step)
 u=sum(t['uniform'] for t in v['tasks'].values());a=sum(t['adaptive'] for t in v['tasks'].values())
 counts['uniform_groups']+=u;counts['adaptive_groups']+=a
 check((u,a)==((32,0) if step<=50 else (12,20)),'uniform_adaptive_split',step)
 draws=v.get('thompson_draws',[])
 check(len(draws)==(0 if step<=50 else 20),'Thompson_draw_count',step)
 if step>50:
  winners=Counter()
  for d in draws:
   winners[d['winner']]+=1;counts['Thompson_draws']+=1
   check(set(d['draws'])==set(arms),'seven_arm_draw_values',step)
   check(d['draws'][d['winner']]>=max(d['draws'].values())-1e-12,'winner_is_max_draw',step)
  check(all(winners[t]==v['tasks'][t]['adaptive'] for t in arms),'draw_winners_match_adaptive_quotas',step)
 for arm,t in v['tasks'].items():
  task_groups[arm]+=t['planned'];counts['task_step_rows']+=1
  for name in ['reward','abs_adv','zero_variance_rate','progress','utility','prior','posterior','evidence','cumulative','cumulative_uniform','cumulative_adaptive']:
   if name in t:fields['task/'+name]+=1
  check(task_groups[arm]==t['cumulative'],'cumulative_exposure_matches',step)
metrics=[json.loads(l) for l in (run/'train_metrics.jsonl').read_text().splitlines() if l.strip()]
check([m['global_step'] for m in metrics]==list(range(1,201)),'all200_training_health_steps')
health=['perf/time_per_step','actor/grad_norm','actor/pg_loss','actor/kl_loss','critic/rewards/mean','response_length/mean']
check(all(all(isinstance(m['metrics'].get(k),(int,float)) and math.isfinite(m['metrics'][k]) for k in health) for m in metrics),'finite_required_health_metrics')
counts['health_metric_steps']=len(metrics)
gpu=Counter()
for q in csv.reader((run/'gpu_samples.csv').open()):
 try:gpu[int(q[1])]+=1
 except (ValueError,IndexError):pass
check(set(gpu)==set(range(8)),'GPU_telemetry_all_eight_cards')
panels={};canonical=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
samples=None
for step in [0,25,75,125,175,200]:
 d=R/'evaluations'/f'JPAC7-{step}'
 s=json.loads((d/'samples.json').read_text())
 if samples is None:samples=s
 check(s==samples and len(s)==500,'same_fixed500_content_order',step)
 q=[json.loads(l) for l in (d/'generation_requests.jsonl').read_text().splitlines() if l.strip()]
 check(len(q)==3500 and Counter(x['task'] for x in q)==Counter({t:500 for t in arms}),'3500_requests_seven_by500',step)
 item={'requested_examples':500,'generation_requests':len(q)}
 p=d/'summary.json'
 if p.exists():
  z=json.loads(p.read_text());item.update(status='scoring_complete',accepted=z['accepted'],missing=z['missing'],macro=z['macro'])
  check(z['requested']==4000 and z['accepted']+z['missing']==4000,'4000_score_jobs_accounted',step)
 else:item['status']='in_progress'
 panels[step]=item
out={'checked_unix':time.time(),'checks_passed':not errors,'errors':errors,'counts':dict(counts),'groups_by_task':dict(task_groups),'duplicate_sample_task_pairs':sum(n-1 for n in selected.values() if n>1),'recorded_field_coverage':dict(fields),'GPU_samples_per_card':dict(gpu),'diagnostics_input_sha256':fingerprint.hexdigest(),'fixed500_canonical_sha256':canonical(samples),'evaluation_panels':panels,'new_model_or_Judge_calls':0,'additional_paid_measurements_required_for_this_stage_report':False if not errors else 'review_errors','report_ready_now':['Methods/configuration','Training health and efficiency','Realized PAC allocation, decision signals, exposure and output-length diagnostics','Completed fixed-panel outcomes at all available planned nodes'],'pending':[f'step{s}: scoring' for s,v in panels.items() if v['status']!='scoring_complete'],'limits':['One training run per condition; case-bootstrap is not training-seed uncertainty','Matched warmup sample/task order is not a shared-weight checkpoint fork; differences already exist at25','Realized quotas are not exact marginal propensities','Training raw response words include thinking; validation parsed response words exclude it','Repeated validation500, not a formal held-out test','No claim of identical private author recipe; frozen public J-orig control used']}
p=R/'analysis/diagnostics/REPORT_READINESS_AUDIT.json';p.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'checks_passed':not errors,'errors':errors,'counts':dict(counts),'duplicates':out['duplicate_sample_task_pairs'],'groups_by_task':dict(task_groups),'fields':dict(fields),'panels':{s:v['status'] for s,v in panels.items()},'file':str(p),'new_model_or_Judge_calls':0}))
