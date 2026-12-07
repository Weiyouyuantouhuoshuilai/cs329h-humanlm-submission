"""Live accepted-score coverage and training health; no model/Judge calls."""
import time,json,statistics,sys,os
from pathlib import Path
from jcn_common import CTL,DATA
from humanlm_project.io import read_json,write_json

def rows(p):
 if not p.exists():return []
 ll=p.read_text().split('\n');out=[]
 for i,l in enumerate(ll):
  if not l.strip():continue
  try:out.append(json.loads(l))
  except json.JSONDecodeError:
   if i<len(ll)-2:raise
 return out

def once():
 result={'unix_time':time.time(),'training':{},'evaluation':{},'no_model_or_Judge_calls':True}
 meta=read_json(CTL/'processes.json');names={'J-fix':meta['J-fix']['run_id'],'C':'rq2-c-ossm-v1','N':'rq2-n-ossm-v1'}
 if 'C150' in meta:names['C150']=meta['C150']['run_id']
 old=rows(DATA/'historical-reference/training_history.jsonl');oi={int(x['_step']):x for x in old};oldkeys=['actor/pg_loss','actor/kl_loss','actor/grad_norm','response_length/mean']
 for name,rid in names.items():
  r=Path('/workspace/humanlm-cache/research/runs')/rid;tr=rows(r/'train_metrics.jsonl')
  if not tr:result['training'][name]={'completed_step':50 if name=='C150' else 0,'health':'restoring_C50' if name=='C150' else 'starting'};continue
  invocation=meta.get(name,{})
  resume_start=invocation.get('resume_started_unix')
  active=[x for x in tr if not resume_start or x['unix_time']>=resume_start]
  tr=active if active else tr
  last=tr[-1];recent=tr[-5:];metrics=last['metrics'];entry={'completed_step':last['global_step'],'latest_log_age_seconds':time.time()-last['unix_time'],'latest':{k:metrics.get(k) for k in oldkeys+['timing_s/step','timing_s/gen']},'median_recent_step_seconds':statistics.median(x['metrics']['timing_s/step'] for x in recent),'task_metrics_last_step':[x for x in rows(r/'task_metrics.jsonl') if x['global_step']==last['global_step']]}
  pid=invocation.get('pid');entry['controller_pid']=pid
  try:os.kill(int(pid),0);alive=True
  except (OSError,TypeError,ValueError):alive=False
  entry['controller_alive']=alive
  tp=read_json(r/'trainer_pid.json').get('pid') if (r/'trainer_pid.json').exists() else None
  try:os.kill(int(tp),0);trainer_alive=True
  except (OSError,TypeError,ValueError):trainer_alive=False
  entry['trainer_pid']=tp;entry['trainer_alive']=trainer_alive
  alive=alive or trainer_alive
  entry['health']='complete' if entry['completed_step'] >= (276 if name=='J-fix' else 150 if name=='C150' else 50) else ('exited_before_target' if not alive else ('stale_check_required' if entry['latest_log_age_seconds']>300 else 'updating'))
  if resume_start:
   entry['resume_from_step']=invocation['resume_from_step'];entry['discarded_previous_tail']=[151,158] if name=='J-fix' else []
   if not active:entry.update(completed_step=invocation['resume_from_step'],health=('restoring_checkpoint' if alive and time.time()-resume_start<600 else 'restore_stalled_or_exited'),latest_log_age_seconds=None)
  if name=='J-fix' and oi:
   matched=[x for x in recent if x['global_step'] in oi];entry['historical_matched_step_health_only']={k:{'current_mean':statistics.mean(x['metrics'][k] for x in matched),'original_mean':statistics.mean(oi[x['global_step']][k] for x in matched)} for k in oldkeys} if matched else {};entry['comparison_warning']='Original GPT-5-mini training / Haiku evaluation vs current gpt-oss; health/length only, not endpoint quality or causal isolation'
  result['training'][name]=entry
 paths={f'Jfix{s}':DATA/'evaluations'/f'Jfix{s}' for s in [0,25,75,125,175,225,276]};paths.update({x:Path('/workspace/humanlm-cache/research/evaluations')/x for x in ['C0','C25','C50','C100','C150','N25','N50','N100']})
 paths.update({f'Jfix{k}_Cerebras':DATA/'cerebras-evaluation'/f'Jfix{k}' for k in [0,175,225,276]})
 for name,p in paths.items():
  if not p.exists():continue
  rr=rows(p/'scores.jsonl') if (p/'scores.jsonl').exists() else [r for i in range(8) for r in rows(p/'score-shards'/str(i)/'scores.jsonl')];index={r['score_key']:r for r in rr};by={}
  for row in index.values():
   if row.get('status')!='ok':continue
   for dim,v in row['scores'].items():by.setdefault(row['metric'],{}).setdefault(dim,[]).append(v)
  summary={'accepted_jobs':len(index),'requested_jobs':4000 if name.startswith('Jfix') else 1000,'metrics':{m:{dim:{'n':len(v),'complete500':len(v)==500,'mean_complete500':statistics.mean(v) if len(v)==500 else None} for dim,v in dims.items()} for m,dims in by.items()}}
  jm=rows(p/'judge_metrics.jsonl');summary['successful_API_calls']=len(jm);summary['recent_API_latency_median_s']=statistics.median(x['latency_seconds'] for x in jm[-100:]) if jm else None;summary['429_rejections']=len(rows(p/'judge_rejections.jsonl'));result['evaluation'][name]=summary
 write_json(CTL/'live-metrics.json',result)
 return result
if __name__=='__main__':
 if len(sys.argv)>1:print(json.dumps(once()));raise SystemExit(0)
 while True:
  try:once()
  except Exception as e:print('PROGRESS_READ_RETRY',type(e).__name__,str(e)[:200],flush=True)
  time.sleep(30)