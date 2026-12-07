from pathlib import Path
import json,statistics,csv,hashlib
R=Path('/workspace/humanlm-cache/research/rq4-j-pac7-v1')
C=Path('/workspace/j-pac7-v1-control')
run=R/'runs/rq4-j-pac7-q-native-v1'
rows=[json.loads(l) for l in (run/'train_metrics.jsonl').read_text().splitlines()]
a=json.loads((C/'stage.json').read_text());ledger=json.loads(Path(a['ledger_path']).read_text())
cost={}
for e in ledger['entries']:
 z=cost.setdefault(e['kind'],{'entries':0,'settled_recorded_USD':0.0,'open_reserved_USD':0.0})
 z['entries']+=1
 if e.get('actual_usd') is not None:z['settled_recorded_USD']+=e['actual_usd']
 else:z['open_reserved_USD']+=e['reserved_usd']
gpu={}
for line in (run/'gpu_samples.csv').open():
 try:
  q=next(csv.reader([line]));i=int(q[1]);v=gpu.setdefault(i,{'samples':0,'util_sum':0.0,'max_memory_MiB':0.0})
  v['samples']+=1;v['util_sum']+=float(q[2]);v['max_memory_MiB']=max(v['max_memory_MiB'],float(q[4]))
 except (ValueError,IndexError):pass
for v in gpu.values():v['mean_sampled_GPU_util_percent']=v.pop('util_sum')/v['samples']
seconds=sum(r['metrics']['perf/time_per_step'] for r in rows)
out={'completed_steps':len(rows),'sum_logged_step_seconds':seconds,'sum_logged_step_hours':seconds/3600,'eight_GPU_training_step_hours':8*seconds/3600,'mean_step_seconds':seconds/len(rows),'median_step_seconds':statistics.median(r['metrics']['perf/time_per_step'] for r in rows),'stage_start_includes_preparation':a['started_unix'],'first_completed_update_unix':rows[0]['unix_time'],'last_completed_update_unix':rows[-1]['unix_time'],'cost_ledger':cost,'GPU_sampled_over_driver_lifetime':gpu,'limits':['Pod rental excluded from API/Modal ledger; GPU hours above cover logged steps, not all setup/idle/evaluation','Recorded API/Modal ledger values are not a provider invoice','Open reservations are ceilings, not settled charges','Sampled GPU mean includes generation/Judge waiting/update/startup, not peak utilization'],'new_model_or_Judge_calls':0}
p=R/'analysis/COST_RESOURCE_SUMMARY.json';p.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
