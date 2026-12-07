"""Offline check of aggregate gaps against native omitted-empty zero handling."""
import json,pathlib,collections,itertools,statistics,time
O=pathlib.Path('/workspace/humanlm-cache/research/jcn-20261203/analysis/reward-behavior')
R=pathlib.Path('/workspace/humanlm-cache/research/runs/research-jfix276-cerebras-20261203-r1')
def load(p):return json.loads(p.read_text())
native={(x['global_step'],x['task']):x for x in map(json.loads,(R/'task_metrics.jsonl').read_text().splitlines())}
groups=collections.defaultdict(list)
for x in map(json.loads,(O/'current_unique_candidate_groups.jsonl').read_text().splitlines()):groups[x['step'],x['task']].append(x)
out=[]
for m in load(O/'raw_to_native_group_signal_consistency.json')['mismatched_batches']:
 key=m['step'],m['task'];gs=groups[key];n=native[key];options=[]
 for g in gs:
  scores=g['scores'];base=(max(scores)-min(scores),float(max(scores)==min(scores)))
  opts=[base]
  if g['candidates']<4:
   zero=scores+[0.0];opts.append((max(zero)-min(zero),float(max(zero)==min(zero))))
  options.append(opts)
 matched=0
 for combination in itertools.product(*options):
  rr=statistics.mean(v[0] for v in combination);tt=statistics.mean(v[1] for v in combination)
  if abs(rr-n['mean_group_range'])<2e-6 and abs(tt-n['zero_variance_group_rate'])<2e-6:matched+=1
 out.append({'step':key[0],'task':key[1],'compatible_with_omitted_empty_zero_handling':matched>0,'compatible_assignments':matched,'not_per_candidate_proof':True})
result={'created_unix':time.time(),'batches':len(out),'compatible_batches':sum(x['compatible_with_omitted_empty_zero_handling'] for x in out),'details':out,'source':'runtime/recipe/humanlm/reward_function.py:107-109,171-174','interpretation':'Native filters empty/malformed parsed fields before Judge and reinserts zero afterwards. Raw Judge JSON omits those entries. Numerical compatibility does not identify actual empty rollout UIDs; deduplication also reduces unique candidate count.','new_Judge_calls':0}
(O/'native_empty_zero_gap_check.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='details'}))
