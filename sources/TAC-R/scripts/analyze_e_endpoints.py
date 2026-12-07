"""Offline RQ1/RQ2 endpoint analysis. All payloads and plots remain on Pod."""
import sys,json,math,re,hashlib,statistics,fcntl,shutil,os
from pathlib import Path
from collections import defaultdict
from jcn_common import R,CTL,DATA,setup
setup()
PREFIX=os.environ['HUMANLM_LABEL_PREFIX']
from humanlm_project.io import read_json,read_jsonl,write_json,digest
from humanlm_project.protocol import STATES
from humanlm_project.rq3.config import GROUPS
from humanlm_project.rq3.analysis import with_training_groups
from humanlm_project.research_analysis import paired_response_difference
OUT=DATA/'analysis';OUT.mkdir(parents=True,exist_ok=True)
_analysis_lock=(OUT/'analysis.writer.lock').open('a');fcntl.flock(_analysis_lock,fcntl.LOCK_EX)
samples=read_json(DATA/'inputs/validation500/samples.json');ids={s['sample_id']:s for s in samples};posts=[{**s,'user_id':s['post_id']} for s in samples]

def maps(rows):
 m=defaultdict(dict);direct=defaultdict(dict)
 for r in rows:
  if r.get('status')!='ok':continue
  sid=r['sample_id'];metric=r['metric'];v=r['scores']
  if metric=='response':m['R'][sid]=v['response']
  elif metric=='response_states':
   for dim in STATES:
    if dim in v:m['S/'+dim][sid]=v[dim]
   if all(dim in v for dim in STATES):m['S'][sid]=statistics.mean(v[dim] for dim in STATES)
  elif metric.startswith('direct_'):
   dim=metric[len('direct_'):]
   if dim in v:m['D/'+dim][sid]=v[dim];direct[sid][dim]=v[dim]
 for sid,v in direct.items():
  if all(dim in v for dim in STATES):m['D'][sid]=statistics.mean(v[dim] for dim in STATES)
 return dict(m)

def project(values):return [{'sample_id':sid,'metric':'response','status':'ok','scores':{'response':v}} for sid,v in values.items()]
def contrast(a,b,key):
 result=paired_response_difference(project(a[key]),project(b[key]),samples)
 paired=set(a[key])&set(b[key]);result['left_paired_mean']=statistics.mean(a[key][s] for s in paired) if paired else None;result['right_paired_mean']=statistics.mean(b[key][s] for s in paired) if paired else None
 if key in ['R','S','D']:result['post_cluster_95_ci']=paired_response_difference(project(a[key]),project(b[key]),posts)['user_cluster_95_ci']
 return result

def pearson(x,y):
 if len(x)<3:return None
 mx=statistics.mean(x);my=statistics.mean(y);den=math.sqrt(sum((v-mx)**2 for v in x)*sum((v-my)**2 for v in y));return sum((a-mx)*(b-my) for a,b in zip(x,y))/den if den else None

def correlation(a,b):
 paired=sorted(set(a)&set(b));x=[a[s] for s in paired];y=[b[s] for s in paired];out={'n':len(paired),'pearson':pearson(x,y),'descriptive_not_causal':True}
 def ranks(v):
  s=sorted(enumerate(v),key=lambda p:p[1]);r=[0.]*len(v);i=0
  while i<len(s):
   j=i+1
   while j<len(s) and s[j][1]==s[i][1]:j+=1
   for k in range(i,j):r[s[k][0]]=(i+j-1)/2
   i=j
  return r
 out['spearman']=pearson(ranks(x),ranks(y)) if paired else None
 if len(paired)>2:
  import numpy as np
  users=sorted(set(ids[s]['user_id'] for s in paired));index={u:i for i,u in enumerate(users)};mom=np.zeros((len(users),6))
  for sid,xx,yy in zip(paired,x,y):mom[index[ids[sid]['user_id']]]+=[1,xx,yy,xx*xx,yy*yy,xx*yy]
  rng=np.random.default_rng(329);w=rng.multinomial(len(users),np.ones(len(users))/len(users),size=5000);v=w@mom;n,sx,sy,sxx,syy,sxy=v.T;den=np.sqrt(np.maximum(0,(sxx-sx*sx/n)*(syy-sy*sy/n)));good=den>0;boot=(sxy[good]-sx[good]*sy[good]/n[good])/den[good]
  out['pearson_user_cluster_95_ci']=np.quantile(boot,[.025,.975]).tolist() if len(boot) else None;out['bootstrap_draws']=5000
 return out

endpoints={};sources={}
paths={f'{PREFIX}{s}':DATA/'evaluations'/f'{PREFIX}{s}' for s in json.loads(os.environ.get('HUMANLM_J_STEPS','[0,25,75,125,175,200]'))}
judge_ids=set()
for label,p in paths.items():
 if not (p/'generations.jsonl').exists() or not ((p/'summary.json').exists() or (p/'generation_result.json').exists()):continue
 rows=read_jsonl(p/'scores.jsonl') if (p/'scores.jsonl').exists() else [];mapping=with_training_groups(maps(rows),GROUPS[PREFIX.rstrip('_')]);length={}
 for task in ['response',*STATES]:
  gs=[g for g in read_jsonl(p/'generations.jsonl') if g.get('task')==task];valid=[g for g in gs if g.get('status')=='generated' and g.get('parsed',{}).get('value')]
  if not gs:continue
  words=[len(re.findall(r'\S+',g['parsed']['value'])) for g in valid];tokens=[g['output_tokens'] for g in gs if g.get('output_tokens') is not None]
  length[task]={'requested_outputs':len(gs),'valid_nonempty':len(valid),'invalid_or_empty':len(gs)-len(valid),'strict_format_checked':sum('strict_format_valid' in g.get('parsed',{}) for g in gs),'strict_format_valid':sum(g.get('parsed',{}).get('strict_format_valid') is True for g in gs),'validation_fallback_count':sum(g.get('parsed',{}).get('validation_fallback_used') is True for g in gs),'parsed_word_mean':statistics.mean(words) if words else None,'parsed_word_median':statistics.median(words) if words else None,'over15_rate_valid':sum(w>15 for w in words)/len(words) if words else None,'over30_rate_valid':sum(w>30 for w in words)/len(words) if words else None,'output_token_mean':statistics.mean(tokens) if tokens else None,'truncated_count':sum(g.get('finish_reason')=='length' for g in gs),'raw_outputs_retained':True}
 for row in rows:
  if row.get('score_identity',{}).get('judge'):judge_ids.add(digest(row['score_identity']['judge']))
 endpoints[label]={'maps':mapping,'means':{k:{'mean':statistics.mean(v.values()),'n':len(v),'missing':500-len(v)} for k,v in mapping.items()},'generation_diagnostics':length};sources[label]={'directory':str(p),'scores_sha256':hashlib.sha256((p/'scores.jsonl').read_bytes()).hexdigest() if (p/'scores.jsonl').exists() else None,'generations_sha256':hashlib.sha256((p/'generations.jsonl').read_bytes()).hexdigest()}
result={'panel_n':500,'users':len(set(s['user_id'] for s in samples)),'posts':len(set(s['post_id'] for s in samples)),'judge_payload_identities':sorted(judge_ids),'endpoints':{k:{a:b for a,b in v.items() if a!='maps'} for k,v in endpoints.items()},'training_diagnostics':{},'RQ2':{},'source_files':sources,'analysis_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'new_model_calls':0,'new_Judge_calls':0,'limits':['single training seed per condition','user/post clustered sampling uncertainty does not measure training-seed uncertainty','correlations are descriptive, not causal mediation','multiple dimensions/checkpoints are exploratory; CIs are nominal']}
if len(judge_ids)>1:result['blocked_comparisons']='Actual Judge payloads differ; do not merge score protocols'
else:
 if (PREFIX+'0') in endpoints:
  base=endpoints[(PREFIX+'0')]['maps']
  for label,e in endpoints.items():
   if not label.startswith(PREFIX) or label==(PREFIX+'0'):continue
   m=e['maps'];changes={k:contrast(m,base,k) for k in m if k in base}
   assoc={}
   for left,right in [('R','S'),('R','D'),('S','D')]+[('S/'+s,'D/'+s) for s in STATES]:
    if left in m and right in m:
     assoc[left+'__'+right]=correlation(m[left],m[right])
     if left in base and right in base:assoc['delta_'+left+'__'+right]=correlation({s:v-base[left][s] for s,v in m[left].items() if s in base[left]},{s:v-base[right][s] for s,v in m[right].items() if s in base[right]})
   result['training_diagnostics'][label]={'changes_vs_Q0':changes,'within_checkpoint_and_change_associations':assoc}
   earlier=[k for k,v in endpoints.items() if k.startswith(PREFIX) and int(k[len(PREFIX):])<int(label[len(PREFIX):]) and all(len(v['maps'].get(t,{}))==500 for t in ['R','S','D'])]
   if earlier and all(len(m.get(t,{}))==500 for t in ['R','S','D']):
    prev=max(earlier,key=lambda k:int(k[len(PREFIX):]));pm=endpoints[prev]['maps']
    result['training_diagnostics'][label]['changes_vs_previous_checkpoint']={'previous':prev,'metrics':{k:contrast(m,pm,k) for k in m if k in pm}}
 for step in [25,50,100,150]:
  for left,right in [(f'C{step}','B'),(f'C{step}','C0'),(f'N{step}','A'),(f'C{step}',f'N{step}'),('B','A'),('C0','B'),('C150','C50'),('C150','N50')]:
   if left not in endpoints or right not in endpoints:continue
   key=left+'_minus_'+right
   if key in result['RQ2']:continue
   a=endpoints[left]['maps'];b=endpoints[right]['maps'];result['RQ2'][key]={k:contrast(a,b,k) for k in ['R','S',*['S/'+s for s in STATES]] if k in a and k in b}
history=DATA/'historical-reference/generation_health_trajectory.json'
if history.exists():
 result['historical_response_generation_health']={'rows':read_json(history),'role':'descriptive reference, not a paired quality claim','judge':'original Haiku, current gpt-oss medium','old_decode_checked':True,'old_full_prompt_and_case_identity_not_reverified_in_this_stage':True}
from humanlm_project.rq3.config import GROUPS
trained=list(GROUPS[PREFIX.rstrip('_')]);untrained=[d for d in STATES if d not in trained]
result['expert']=PREFIX.rstrip('_')
result['trained_dimensions']=trained;result['untrained_dimensions']=untrained
result['response_mode']='unconditioned expert with official eval_only prompt; not the future two-stage responder'
write_json(OUT/'results.json',result)
lines=['# E expert: fixed validation500 R/S/D','', 'Training rewards are not endpoint estimates. All scores/lengths below are fixed-panel results.','', '|Endpoint|R (n)|S complete-case (n)|D complete-case (n)|','|---|---:|---:|---:|']
for label,e in endpoints.items():
 cells=[]
 for metric in ['R','S','D']:
  v=e['means'].get(metric);cells.append(f"{v['mean']:.5f} ({v['n']})" if v else ('scoring pending' if label.startswith(PREFIX) else 'not measured'))
 lines.append('|'+label+'|'+'|'.join(cells)+'|')
lines+=['','|Dimension|Role|S|D|','|---|---|---:|---:|']
for label,e in endpoints.items():
 for dim in STATES:
  sm=e['means'].get('S/'+dim,{});dm=e['means'].get('D/'+dim,{})
  lines.append('|'+label+'/'+dim+'|'+('trained' if dim in trained else 'untrained')+'|'+str(sm.get('mean'))+'|'+str(dm.get('mean'))+'|')
lines+=['','|Checkpoint vs Q0|Metric|Paired change|95% user CI|n|','|---|---|---:|---|---:|']
for label,diagnostics in result['training_diagnostics'].items():
 for metric,value in diagnostics['changes_vs_Q0'].items():
  lines.append('|'+label+'|'+metric+'|'+str(value['difference_left_minus_right'])+'|'+str(value['user_cluster_95_ci'])+'|'+str(value['paired_n'])+'|')
lines+=['', 'Trained dimensions: '+', '.join(trained), 'Untrained dimensions: '+', '.join(untrained), '', result['response_mode']]
lines+=['','Expert analysis contains per-checkpoint six S/D differences, user/post intervals, within-checkpoint and change correlations in results.json.','',*['- '+s for s in result['limits']]]
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
try:
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 js=sorted((int(k[len(PREFIX):]),v) for k,v in endpoints.items() if k.startswith(PREFIX));fig,axes=plt.subplots(2,3,figsize=(14,8))
 for ax,k in zip(axes[0],['R','S','D']):
  vals=[(s,e['means'][k]['mean']) for s,e in js if k in e['means']]
  if vals:ax.plot(*zip(*vals),marker='o')
  ax.set_title(k);ax.set_xlabel('Training step');ax.grid(alpha=.25)
 for ax,prefix in zip(axes[1,:2],['S/','D/']):
  for dim in STATES:
   vals=[(s,e['means'][prefix+dim]['mean']) for s,e in js if prefix+dim in e['means']]
   if vals:ax.plot(*zip(*vals),marker='o',label=dim)
  ax.set_title(prefix+'six dimensions');ax.legend(fontsize=7);ax.grid(alpha=.25)
 for task in ['response',*STATES]:
  vals=[(s,e['generation_diagnostics'][task]['parsed_word_mean']) for s,e in js if task in e['generation_diagnostics'] and e['generation_diagnostics'][task]['parsed_word_mean'] is not None]
  if vals:axes[1,2].plot(*zip(*vals),marker='o',label=task)
 axes[1,2].set_title('Parsed output words');axes[1,2].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/'e_core_trajectories.png',dpi=160);plt.close(fig)
except ImportError:pass
# Retain each completed analysis version when later panels or Judge comparisons arrive.
snapshot_key=digest({'sources':sources,'analysis':result['analysis_sha256'],'judges':sorted(judge_ids)})[:20]
snapshot=OUT/'snapshots'/snapshot_key
snapshot.mkdir(parents=True,exist_ok=True)
for filename in ['results.json','REPORT.md','e_core_trajectories.png']:
 if (OUT/filename).exists():shutil.copy2(OUT/filename,snapshot/filename)
shutil.copy2(Path(__file__),snapshot/'analyze_e_endpoints.py')
shutil.copy2(CTL/'jcn_common.py' if (CTL/'jcn_common.py').exists() else R/'scripts/jcn_common.py',snapshot/'jcn_common.py')
print(json.dumps({'endpoints':list(endpoints),'expert_nodes':list(result['training_diagnostics']),'RQ2_comparisons':list(result['RQ2']),'output':str(OUT),'new_model_or_Judge_calls':0}),flush=True)