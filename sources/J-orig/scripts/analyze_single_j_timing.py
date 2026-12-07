"""Offline timing/GPU/Judge overlap summary. Payloads and outputs remain on Pod."""
import argparse,csv,datetime,hashlib,json,statistics,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--control',required=True)
 a=p.parse_args();root=Path(a.root).resolve();ctl=Path(a.control).resolve()
 if any(not x.is_relative_to('/workspace') for x in [root,ctl]):raise ValueError('Pod-only analysis')
 cfg=json.loads((ctl/'J-fix.json').read_text());stage=json.loads((ctl/'stage.json').read_text())
 run=root/'runs'/cfg['run_id']
 steps=[json.loads(x) for x in (run/'train_metrics.jsonl').read_text().splitlines()][-5:]
 jm=[json.loads(x) for x in (run/'judge_metrics.jsonl').read_text().splitlines()]
 entries=json.loads(Path(stage['ledger_path']).read_text())['entries'];starts={e['key']:e['time'] for e in entries}
 intervals=[{'start':starts[m['attempt_id']],'end':starts[m['attempt_id']]+m['latency_seconds']} for m in jm if m['attempt_id'] in starts]
 gpu=list(csv.reader((run/'gpu_samples.csv').read_text().splitlines()))[-480:]
 zero=overlap=0
 for row in gpu:
  if float(row[2])!=0:continue
  zero+=1
  stamp=datetime.datetime.strptime(row[0].strip(),'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc).timestamp()
  overlap+=any(x['start']<=stamp<=x['end'] for x in intervals)
 lat=sorted(m['latency_seconds'] for m in jm[-160:])
 keys=['timing_s/gen','timing_s/update_actor','timing_s/old_log_prob','timing_s/ref','timing_s/update_weights','timing_s/step','timing_s/agent_loop/generate_sequences/max']
 result={'run_id':cfg['run_id'],'last_step':steps[-1]['global_step'],'created_unix':time.time(),
  'mean_recent5_step_seconds':{k:statistics.mean(s['metrics'][k] for s in steps) for k in keys},
  'recent160_Judge_latency':{'mean':statistics.mean(lat),'p50':lat[len(lat)//2],'p90':lat[int(.9*(len(lat)-1))],'max':max(lat)},
  'GPU_last480_samples':{'mean_util':statistics.mean(float(x[2]) for x in gpu),'peak':max(float(x[2]) for x in gpu),'zero_samples':zero,'zero_with_Judge_inflight':overlap,'zero_overlap_fraction':overlap/zero if zero else None},
  'limits':['Asynchronous Judge waiting is included in gen; Judge latency must not be added to gen again.','Overlap is observational, not an exact causal split of all idle time.','In-flight intervals are approximated from request reservations plus recorded HTTP duration.'],
  'new_model_or_Judge_calls':0,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
 out=root/'analysis/performance'/('through_step_'+str(result['last_step']));out.mkdir(parents=True,exist_ok=True)
 (out/'inputs.json').write_text(json.dumps({'steps':steps,'recent_judge_latencies':lat,'judge_intervals':intervals,'GPU_rows':gpu},indent=2))
 (out/'summary.json').write_text(json.dumps(result,indent=2));(out/'reproduce.py').write_text(Path(__file__).read_text())
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
