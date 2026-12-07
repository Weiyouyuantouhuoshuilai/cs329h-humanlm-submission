"""Lightweight closed-run GPU, progress, API cost and endpoint monitor."""
import pathlib,json,time,os,sys,subprocess,statistics,collections
C=pathlib.Path('/workspace/jcn-closed-control');P=pathlib.Path('/workspace/cs329h-research-closed-20261203');DATA=pathlib.Path('/workspace/humanlm-cache/research/closed-jcn-20261203');DATA.mkdir(exist_ok=True)
sys.path.insert(0,str(P/'src'))
from humanlm_project.credentials import load_project_env
load_project_env(P);os.environ['WANDB_LOG_MODEL']='false'
import wandb
try:w=wandb.init(entity=os.environ.get('WANDB_ENTITY','r92chen-tredence'),project='cs329h-humanlm',id='closed-jcn-monitor-20261203',resume='allow',group='closed-jcn-20261203',config={'no_extra_Judge_calls':True})
except Exception:w=None
def rows(p):
 if not p.exists():return []
 out=[]
 for s in p.read_text().splitlines():
  try:out.append(json.loads(s))
  except json.JSONDecodeError:pass
 return out
while True:
 a=json.loads((C/'stage.json').read_text());now=time.time();snapshot={'unix_time':now,'training':{},'evaluation':{},'API_and_Modal_cap_usd':a['total_cap_usd'],'Pod_rental_separate':True}
 lease=(now-a['lease_started_unix'])/3600*a['lease_rate_usd_per_hour'];snapshot['Pod_rental_since_closed_launch_usd']=lease
 metrics={}
 for label in ['J-fix','C','N']:
  cfg=json.loads((C/(label+'.json')).read_text());r=pathlib.Path(cfg['resources']['storage_root'])/'runs'/cfg['run_id'];rr=rows(r/'train_metrics.jsonl');latest=rr[-1] if rr else None
  recent=rr[-10:];steps=[v['metrics']['timing_s/step'] for v in recent if v['metrics'].get('timing_s/step')]
  api=rows(r/'judge_metrics.jsonl');rejections=rows(r/'judge_rejections.jsonl')
  checkpoint=(r/'latest_checkpointed_iteration.txt').read_text().strip() if (r/'latest_checkpointed_iteration.txt').exists() else None
  lat=[v['latency_seconds'] for v in api[-100:] if isinstance(v.get('latency_seconds'),(int,float))]
  entry={'completed_step':latest['global_step'] if latest else 0,'checkpoint':int(checkpoint) if checkpoint else None,'target_step':cfg['science']['horizon'],'recent_step_median_s':statistics.median(steps) if steps else None,'successful_Judge_calls':len(api),'recent_Judge_latency_median_s':statistics.median(lat) if lat else None,'429_count':sum(v.get('http_status')==429 for v in rejections),'last_log_age_s':now-(r/'console.log').stat().st_mtime if (r/'console.log').exists() else None}
  snapshot['training'][label]=entry;metrics[label+'/step']=entry['completed_step'];metrics[label+'/judge_success']=len(api);metrics[label+'/429']=entry['429_count']
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True)
 snapshot['GPU']=[list(map(float,line.split(','))) for line in gpu.splitlines()]
 for index,util,used,total in snapshot['GPU']:metrics['GPU/'+str(int(index))+'/utilization']=util;metrics['GPU/'+str(int(index))+'/memory_used_MiB']=used
 ledger=pathlib.Path(a['ledger_path']);es=json.loads(ledger.read_text())['entries'] if ledger.exists() else []
 committed=sum(e['actual_usd'] if e.get('actual_usd') is not None else e['reserved_usd'] for e in es);settled=sum(e.get('actual_usd') or 0 for e in es)
 snapshot.update(API_and_Modal_committed_usd=committed,API_and_Modal_settled_usd=settled)
 for q in (DATA/'evaluations').glob('*/summary.json'):
  try:snapshot['evaluation'][q.parent.name]=json.loads(q.read_text())
  except json.JSONDecodeError:pass
 if committed>=a['total_cap_usd']-5 or now>=a['deadline_unix']-600:
  for label in ['J-fix','C','N']:
   cfg=json.loads((C/(label+'.json')).read_text());r=pathlib.Path(cfg['resources']['storage_root'])/'runs'/cfg['run_id']
   if r.exists():(r/'STOP_AFTER_STEP').write_text('Closed stage budget/deadline protective checkpoint')
  snapshot['protective_checkpoint_requested']=True
 tmp=C/'live.tmp';tmp.write_text(json.dumps(snapshot,indent=2));tmp.replace(C/'live.json')
 metrics.update({'cost/API_Modal_committed':committed,'cost/API_Modal_settled':settled,'cost/Pod_rental_separate':lease})
 if w:
  try:w.log(metrics)
  except Exception:w=None
 if now>a['deadline_unix']:break
 time.sleep(30)
