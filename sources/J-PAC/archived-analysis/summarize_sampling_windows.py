"""Reuse PAC window summaries for seven tasks, adding recorded lengths; CPU only."""
import argparse,json,statistics,time,csv,hashlib
from pathlib import Path
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',required=True,type=Path);args=ap.parse_args()
r=args.root/'runs/rq4-j-pac7-q-native-v1'
metrics=[json.loads(l) for l in (r/'train_metrics.jsonl').read_text().splitlines() if l.strip()]
through=max(x['global_step'] for x in metrics)
arms=('stance','emotion','belief','value','goal','communication','response')
reports={};records=[];fingerprint=hashlib.sha256()
for step in range(1,through+1):
 p=r/'pac_diagnostics'/f'{step:04d}.json';raw=p.read_bytes();fingerprint.update(str(step).encode()+raw)
 v=json.loads(raw);reports[step]=v
 assert sum(x['planned'] for x in v['tasks'].values())==32
 for arm in arms:
  x=v['tasks'][arm];gs=[q for q in v['trajectory_rows'] if q['task']==arm]
  mean=lambda vals:statistics.mean(vals) if vals else None
  records.append({'step':step,'phase':v['phase'],'task':arm,**{k:x.get(k) for k in ['planned','observed','uniform','adaptive','cumulative','cumulative_uniform','cumulative_adaptive','reward','abs_adv','zero_variance_rate','progress','utility']},'posterior_mean':x['posterior'][0],'posterior_variance':x['posterior'][1],'candidate_trajectories':len(gs),'mean_raw_output_words':mean([g['raw_words'] for g in gs if g.get('raw_words') is not None]),'mean_response_tokens':mean([g['response_tokens'] for g in gs if g.get('response_tokens') is not None]),'response_cap_proxy_rate':mean([int(g['response_cap_proxy']) for g in gs if g.get('response_cap_proxy') is not None]),'diagnostics_sha256':hashlib.sha256(raw).hexdigest()})
windows=[]
for lo,hi in [(1,25),(26,50),(51,75),(76,100),(101,125),(126,150),(151,175),(176,200)]:
 ss=[reports[i] for i in range(lo,min(hi,through)+1)]
 if not ss:continue
 out={'steps':[lo,min(hi,through)],'planned_window_end':hi,'complete_window':through>=hi,'total_stage_groups':0,'tasks':{}}
 for arm in arms:
  zz=[v['tasks'][arm] for v in ss];valid=[x for x in zz if x['reward'] is not None and x['observed']>0]
  gs=[g for v in ss for g in v['trajectory_rows'] if g['task']==arm]
  z={'groups':sum(x['planned'] for x in zz),'observed_groups':sum(x['observed'] for x in zz),'uniform_groups':sum(x['uniform'] for x in zz),'Thompson_groups':sum(x['adaptive'] for x in zz),'mean_training_reward_per_step':statistics.mean(x['reward'] for x in valid) if valid else None,'mean_reward_weighted_by_observed_groups':sum(x['reward']*x['observed'] for x in valid)/sum(x['observed'] for x in valid) if valid else None,'mean_abs_advantage_proxy':statistics.mean(x['abs_adv'] for x in zz if x['abs_adv'] is not None),'mean_utility':statistics.mean(x['utility'] for x in zz if x['utility'] is not None),'mean_raw_output_words':statistics.mean(g['raw_words'] for g in gs if g.get('raw_words') is not None),'mean_response_tokens':statistics.mean(g['response_tokens'] for g in gs if g.get('response_tokens') is not None),'end_posterior':zz[-1]['posterior']}
  out['tasks'][arm]=z;out['total_stage_groups']+=z['groups']
 windows.append(out)
out=args.root/'analysis/diagnostics';out.mkdir(exist_ok=True,parents=True)
with (out/'PAC_task_metrics_by_step.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
payload={'through_completed_step':through,'input_fingerprint':fingerprint.hexdigest(),'windows':windows,'notes':['Training rewards and exposure statistics, not fixed-panel validation alignment','Rewards under changing sampled cases are descriptive, not causal learning curves','Per-step means and observed-group-weighted means are both labeled','Raw output words for response include thinking; state tasks disable thinking','Response cap is a token-count proxy, not a decoder finish_reason','Abs advantage is not parameter gradient norm','Realized task quotas are not exact marginal propensities','One training seed; partial windows explicitly marked'],'new_model_or_Judge_calls':0}
(out/'PAC_sampling_windows.json').write_text(json.dumps(payload,indent=2)+'\n')
print(json.dumps({'through_step':through,'windows':len(windows),'groups':sum(v['total_stage_groups'] for v in windows),'csv_rows':len(records),'output':str(out),'new_model_or_Judge_calls':0}))
