"""Link proven identity mismatch to actual recorded training Judge requests, no API calls."""
import os
os.nice(10)
from pathlib import Path
import sys,json,hashlib,collections,pyarrow.parquet as pq,pyarrow as pa,pyarrow.compute as pc
from datasets import Dataset
ROOT=Path('/workspace/cs329h-runpod');sys.path.insert(0,str(ROOT/'src'));from humanlm_project.official_judge import context
OUT=ROOT/'analysis/output/runpod/rq1/historical_training_audit';trees=json.loads((OUT/'dataset_historical_trees.json').read_text());old=next(x for x in trees if x['revision'].startswith('18f'))
arrays=[]
for f in old['files']:
 if '/train-' not in f['path']:continue
 q=OUT/'historical_dataset_blobs'/(f['lfs']['oid']+'.parquet');arrays.extend(pc.match_substring(pq.read_table(q,columns=['prompt'])['prompt'],'"name": "HUMAN"').to_pylist())
assert sum(arrays)==6086
selection=Dataset.from_dict({'idx':list(range(len(arrays)))}).shuffle(seed=42,keep_in_memory=True).select(range(len(arrays)//2))['idx'];selected=[arrays[i] for i in selection];assert sum(selected)==3023
rows=pq.read_table('/workspace/humanlm-cache/data/opinion-50p/train.parquet').to_pylist();lookup={}
def key(c,g):return hashlib.sha256((c+'\0'+g).encode()).hexdigest()
for i,row in enumerate(rows):
 assert row['extra_info']['index']==i
 k=key(context(json.loads(row['extra_info']['raw_prompt'])),row['reward_model']['ground_truth'])
 if k in lookup:assert lookup[k]==selected[i],'Ambiguous affected status'
 lookup[k]=selected[i]
counts=collections.Counter();examples=[]
run=Path('/workspace/humanlm-cache/runs/opinion-joint-276-runpod-20261128')
for path in (run/'judge_raw').glob('*.json'):
 d=json.loads(path.read_text());s=d['prompt'];c=s.split('<|The Start of Context|>\n',1)[1].split('\n<|The End of Context|>',1)[0];gt=s.split('<|The Start of Ground Truth Response|>\n',1)[1].split('\n<|The End of Ground Truth Response|>',1)[0];flag=lookup[key(c,gt)];counts['requests']+=1;counts['affected_requests']+=flag
 if flag and len(examples)<5:examples.append(path.name)
result={'counts':dict(counts),'example_raw_record_files':examples,'interpretation':'Affected historical identity rows occur in persisted actual training Judge requests, not merely a hypothetical preprocessing output. Counts include retries and seven tasks; not unique examples. No raw text replicated into this summary.'}
(OUT/'actual_identity_affected_requests.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
