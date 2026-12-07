"""Offline causal-path diagnostics using persisted training Judge batches; no model calls."""
import json,re,sys,bisect,statistics,collections,math
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.official_judge import group as parse_group
RUN=Path('/workspace/humanlm-cache/runs/opinion-joint-276-runpod-20261128');OUT=ROOT/'analysis/output/runpod/rq1/verbosity_root_cause';OUT.mkdir(parents=True,exist_ok=True)
def load(p):return [json.loads(s) for s in p.read_text().split('\n') if s.strip()]
metrics=load(RUN/'train_metrics.jsonl');ends=[x['unix_time'] for x in metrics];attempts={x['attempt_id']:x['task'] for x in load(RUN/'judge_attempts.jsonl')};records=[];errors=collections.Counter()
for p in (RUN/'judge_raw').glob('*.json'):
 try:
  d=json.loads(p.read_text());task=attempts.get(p.stem)
  if task not in ['stance','emotion','belief','value','goal','communication','response']:errors['no_task']+=1;continue
  mark=f'<|The Start of Generated {task}s|>\n';end=f'\n<|The End of Generated {task}s|>'
  candidates=json.loads(d['prompt'].split(mark,1)[1].split(end,1)[0]);n=len(candidates)
  response=d['response'];raw=response['choices'][0]['message']['content'];scores=parse_group(raw,n);timestamp=float(response['created']);idx=bisect.bisect_left(ends,timestamp)
  step=metrics[idx]['global_step'] if idx<len(metrics) else None
  for j,z in enumerate(scores,1):
   text=candidates[str(j)];records.append({'attempt_id':p.stem,'task':task,'step_approx':step,'created':timestamp,'group_n':n,'candidate':j,'words':len(text.split()),'score':z['score'],'empty':not bool(text.strip()),'reply_marker':bool(re.search(r'^\s*(?:NTA|YTA|NAH|ESH|INFO)\b|^\s*(?:you (?:are|should|need)|I (?:agree|completely agree))\b',text,re.I)),'thought':z.get('thought',''),'text':text})
 except Exception as e:errors[type(e).__name__]+=1
frame=pd.DataFrame(records);frame.to_csv(OUT/'training_candidate_rewards.csv',index=False)
summary=[]
for task,d in frame.groupby('task'):
 for lo,hi in [(1,50),(51,100),(101,175),(176,276)]:
  a=d[(d.step_approx>=lo)&(d.step_approx<=hi)];good=bad=tie=0;deltas=[];advlong=[];examples=[]
  for _,g in a.groupby('attempt_id'):
   if len(g)!=4 or g['empty'].any() or g.words.max()==g.words.min():continue
   short=g[g.words==g.words.min()].score.mean();long=g[g.words==g.words.max()].score.mean();delta=float(long-short);deltas.append(delta);good+=delta>1e-9;bad+=delta<-1e-9;tie+=abs(delta)<=1e-9
   sd=g.score.std(ddof=1)
   if sd>0:advlong.append(float((long-g.score.mean())/(sd+1e-6)))
  summary.append({'task':task,'steps':[lo,hi],'candidates':len(a),'mean_words':float(a.words.mean()) if len(a) else None,'over15_rate':float((a.words>15).mean()) if len(a) else None,'mean_training_judge_score':float(a.score.mean()) if len(a) else None,'reply_marker_rate':float(a.reply_marker.mean()) if len(a) else None,'full4_groups_with_length_variation':len(deltas),'longest_beats_shortest':good,'longest_loses_shortest':bad,'ties':tie,'mean_longest_minus_shortest_reward':statistics.mean(deltas) if deltas else None,'mean_longest_normalized_advantage':statistics.mean(advlong) if advlong else None})
pd.DataFrame(summary).to_csv(OUT/'training_length_reward_summary.csv',index=False)
report={'scope':'Persisted actual training Judge prompts and returns; successful parse only, no API calls.','parse_errors':dict(errors),'candidate_records':len(frame),'judge_groups':int(frame.attempt_id.nunique()),'summary':summary,'limits':['Step mapping is approximate via provider timestamp and first trainer step-end >=created; not an exact rollout UID join.','Judge candidates are deduplicated by native reward manager; analysis of four-unique-candidate batches excludes smaller batches.','Raw reward association does not prove gradient-level causal attribution.','These are training samples and trainingGPT5mini scores, not heldoutHaiku C.']}
(OUT/'training_reward_diagnostics.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'candidate_records':len(frame),'judge_groups':report['judge_groups'],'errors':dict(errors),'summary':summary}))
