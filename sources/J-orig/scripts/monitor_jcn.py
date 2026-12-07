"""One monitoring W&B writer: GPU telemetry, fixed-panel curves, offline analysis."""
import sys,os,time,json,csv,subprocess,statistics
from pathlib import Path
from jcn_common import R,CTL,DATA,setup
setup()
from humanlm_project.io import read_json,write_json,append_jsonl
try:
 import wandb
 wb=wandb.init(entity=os.environ.get('WANDB_ENTITY','r92chen-tredence'),project='cs329h-humanlm',id='jcn-monitor-20261203',name='J-fix C N GPU and fixed500',resume='allow',dir=str(CTL),config={'scope':'monitoring_only','judge_calls':0,'panel_size':500})
 for cond in ['Jfix','C','N']:
  wandb.define_metric(cond+'/eval_step');wandb.define_metric(cond+'/validation/*',step_metric=cond+'/eval_step')
except Exception as e:wb=None;print('Monitor W&B fallback',type(e).__name__,flush=True)
seen={};last_analysis=0;analysis=None;started=time.time()
while True:
 a=read_json(CTL/'stage.json');now=time.time();payload={'wall_seconds':now-a['lease_started_unix']};gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,utilization.memory,memory.used,memory.total','--format=csv,noheader,nounits'],text=True)
 for row in csv.reader(gpu.splitlines()):
  i=int(row[0]);payload.update({f'gpu/{i}/compute_pct':float(row[1]),f'gpu/{i}/memory_rw_pct':float(row[2]),f'gpu/{i}/vram_gib':float(row[3])/1024})
 if wb:
  try:wb.log(payload)
  except Exception as e:print('Monitor log failure',type(e).__name__,flush=True)
 append_jsonl(CTL/'gpu-and-cost-monitor.jsonl',{'unix_time':now,**payload})
 paths={f'Jfix{s}':DATA/'evaluations'/f'Jfix{s}' for s in [0,25,75,125,175,225,276]}
 paths.update({x:Path('/workspace/humanlm-cache/research/evaluations')/x for x in ['A','B','C25','C50','C100','N25','N50','N100']})
 for label in ['A','B']:
  if not (paths[label]/'summary.json').exists():paths[label]=DATA/'B500-statev1'/label
 changed=False
 for label,d in paths.items():
  p=d/'summary.json'
  if not p.exists() or seen.get(label)==p.stat().st_mtime_ns:continue
  s=read_json(p);seen[label]=p.stat().st_mtime_ns;changed=True
  cond='Jfix' if label.startswith('Jfix') else 'C' if label in ['B','C25','C50','C100'] else 'N';step=int(label[4:]) if label.startswith('Jfix') else int(label[1:]) if label[0] in ['C','N'] and label[1:].isdigit() else 0
  values={cond+'/eval_step':step,cond+'/validation/missing_jobs':s.get('missing',0)}
  for metric,dims in s.get('metrics',{}).items():
   for dim,v in dims.items():
    if v.get('mean') is not None:values[cond+'/validation/'+metric+'/'+dim]=v['mean'];values[cond+'/validation/n/'+metric+'/'+dim]=v['n']
  if wb:
   try:wb.log(values)
   except Exception as e:print('Endpoint W&B log failure',type(e).__name__,flush=True)
  print('FIXED500_ENDPOINT_AVAILABLE',label,'accepted',s.get('accepted'),'missing',s.get('missing'),flush=True)
 if changed and (analysis is None or analysis.poll() is not None):
  log=(CTL/'endpoint-analysis.log').open('a');analysis=subprocess.Popen([sys.executable,str(CTL/'analyze-jcn-endpoints.py')],stdout=log,stderr=subprocess.STDOUT)
 # No fake cost settlement: GPU allocations remain upper reservations until reconciled.
 ledger=Path(a['ledger_path']);entries=read_json(ledger).get('entries',[]) if ledger.exists() else []
 api=sum(x['actual_usd'] for x in entries if x.get('kind') in ('judge','judge_byok_evaluation') and x.get('actual_usd') is not None);modal_upper=sum(x.get('reserved_usd',0) for x in entries if x.get('kind')=='modal_compute_upper');lease=(now-a['lease_started_unix'])/3600*a['lease_rate_usd_per_hour']
 lane_path=DATA/'cerebras-evaluation/api_budget.json'
 if lane_path.exists():
  lane_actual=sum(x.get('actual_usd') or 0 for x in read_json(lane_path).get('entries',[]))
  global_old_byok=sum(x.get('actual_usd') or 0 for x in entries if x.get('kind')=='judge_byok_evaluation')
  api+=max(0,lane_actual-global_old_byok)
 snapshot={'unix_time':now,'new_stage_lease_estimate_usd':lease,'new_stage_API_buffered_usd':api,'modal_reserved_upper_usd':modal_upper,'agent_guard_cap_usd':a['total_cap_usd'],'agent_guard_remaining_minutes':(a['deadline_unix']-now)/60,'P0_cost_not_reset':True,'pod_still_billing':True,'endpoint_summaries_seen':list(seen)};write_json(CTL/'cost-and-endpoints.json',snapshot)
 if now>a['deadline_unix']:
  print('STAGE_DEADLINE: stop launching work; Pod lifecycle not changed, data preserved',flush=True);break
 time.sleep(10)
if wb:wb.finish()