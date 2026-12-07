"""Offline validation of a proposed identity adapter; never writes corrected datasets/configs."""
import os
os.nice(10)
import sys,json,copy,collections,itertools,hashlib,csv
from pathlib import Path
import pyarrow.parquet as pq
ROOT=Path('/workspace/cs329h-runpod');sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.training_data import normalize,upstream_mapper
from humanlm_project.protocol import messages_for
OUT=ROOT/'analysis/output/runpod/rq1/historical_training_audit';trees=json.loads((OUT/'dataset_historical_trees.json').read_text());old=next(x for x in trees if x['revision'].startswith('18f'));base=Path('/workspace/humanlm-cache/huggingface/hub/datasets--snap-stanford--humanual-opinion/snapshots/26afa1a5cfbc2d4318be56ffe0851c29e1b38b81')
def stream(split,columns=None):
 for f in old['files']:
  if '/'+split+'-' not in f['path']:continue
  for b in pq.ParquetFile(OUT/'historical_dataset_blobs'/(f['lfs']['oid']+'.parquet')).iter_batches(batch_size=64,columns=columns):yield from b.to_pylist()
mapping={};reverse={};conflicts=[]
for r in stream('train',['user_id','metadata']):
 alias=json.loads(r['metadata'])['target_user_id'];anon=r['user_id']
 if anon in mapping and mapping[anon]!=alias:conflicts.append('anonymous_id_multiple_aliases')
 if alias in reverse and reverse[alias]!=anon:conflicts.append('alias_multiple_anonymous_ids')
 mapping[anon]=alias;reverse[alias]=anon
assert not conflicts
report={'scope':'Proposal fixture only; alias map lives in process memory, not production files. No corrected dataset, model inference, Judge calls, configuration changes or retraining.','map_source':'train-only metadata in public historical18f3snapshot','train_users':len(mapping),'mapping_conflicts':conflicts}
# Pure proposed adapter; preserves IDs and all non-target authors.
def candidate(sample):
 uid=sample['user_id']
 if uid not in mapping:raise ValueError('No independently validated target alias')
 result=copy.deepcopy(sample);prompt=result['prompt'];prompt=json.loads(prompt) if isinstance(prompt,str) else prompt
 for m in prompt:
  metadata=m['metadata'];metadata=json.loads(metadata) if isinstance(metadata,str) else metadata
  if metadata.get('author')==mapping[uid]:metadata['author']=uid
  m['metadata']=metadata
 result['prompt']=prompt
 return result
mapper,_=upstream_mapper();counts={}
for split in ['train','val']:
 native=mapper.make_map_fn(split);oldstream=stream(split,['prompt','user_id','post_id','completion'])
 def currents():
  for f in sorted((base/'data').glob(split+'-*.parquet')):
   for b in pq.ParquetFile(f).iter_batches(batch_size=64):yield from b.to_pylist()
 c=collections.Counter()
 for i,(historical,raw) in enumerate(itertools.zip_longest(oldstream,currents())):
  assert historical and raw
  assert (historical['user_id'],historical['post_id'],historical['completion'])==(raw['user_id'],raw['post_id'],raw['completion'])
  c['rows']+=1
  if raw['user_id'] not in mapping:c['missing_train_alias']+=1;continue
  before=copy.deepcopy(raw);fixed=candidate(raw);assert raw==before
  fnrow=native(normalize(fixed),i);hp=json.loads(historical['prompt']);fp=fnrow['prompt']
  assert fp[1:]==hp[1:],'Fixed context must exactly match historical speaker-labeled context'
  assert fnrow['extra_info']['target_user_id']==raw['user_id'] and fnrow['reward_model']['ground_truth']==raw['completion']
  # Check shared evaluation builder sees identical context to native train mapper.
  assert messages_for(fixed)[1:]==fp[1:]
  # Repeat adapter: normalized JSON representation should be identical.
  assert candidate(fixed)==fixed
  c['native_and_eval_context_equal_historical']+=1;c['idempotent_nonmutating_identity_preserving']+=1
 counts[split]=dict(c);print('FIX_DESIGN',split,json.dumps(dict(c)),flush=True)
report['offline_repair_context_validation']=counts
# Existing paper-test input metadata only; no generation/scoring or historical test download.
paper=json.loads((ROOT/'artifacts/runpod-bootstrap/evaluations/paper_test/samples.json').read_text());pcounts=collections.Counter();flags={}
for row in paper:
 uid=row['user_id'];pcounts['rows']+=1
 if uid not in mapping:pcounts['missing_train_alias']+=1;flags[row['sample_id']]=None;continue
 context=json.loads(row['prompt']) if isinstance(row['prompt'],str) else row['prompt'];lost=0
 for m in context:
  md=json.loads(m['metadata']) if isinstance(m['metadata'],str) else m['metadata']
  lost+=md.get('author')==mapping[uid] and md.get('author')!=uid
 flags[row['sample_id']]=bool(lost);pcounts['affected_rows']+=bool(lost);pcounts['lost_target_markers']+=lost
report['existing_paper_test_identity_scope']=dict(pcounts)
# Summarize existing original response test scores by affected input; no Judge calls.
scores=ROOT/'artifacts/runpod-bootstrap/evaluations/paper_test/scores.anthropic.jsonl';groups=collections.defaultdict(lambda:collections.defaultdict(float));structure=None
for line in scores.open():
 if not line.strip():continue
 r=json.loads(line);structure=structure or {'keys':list(r)}
 if r.get('status')!='accepted' and r.get('status')!='ok':continue
 metric=r.get('metric');flag=flags.get(r.get('sample_id'))
 # Store structure only if the scorer schema differs; never infer a metric.
 if metric=='response':
  val=r.get('score',r.get('scores',{}).get('response'))
  if val is not None:g=groups[str(flag)];g['n']+=1;g['score_sum']+=float(val)
report['existing_paper_response_score_strata']={k:{'n':int(v['n']),'mean':v['score_sum']/v['n']} for k,v in groups.items()};report['paper_score_schema']=structure
report['acceptance_requirements']=['No production changes in this validation','Train-derived alias map one-to-one; unknown/conflicting identity fails instead of guessing','Do not change anonymous IDs, raw row hashes, selected IDs/order, persona, text, task prompts, reward, tokenizer or hyperparameters','Apply one shared adapter to native preprocessing and protocol.messages_for; Judge context follows the same messages','New processed-data/protocol versions and cache keys; retain originals; do not reuse stale generations or scores','Old checkpoint weights remain trained on defective inputs; evaluation-only repair does not repair their training history']
(OUT/'identity_fix_design_validation.json').write_text(json.dumps(report,indent=2)+'\n');print('PAPER_SCOPE',json.dumps(dict(pcounts)),flush=True);print('PAPER_SCORE_STRATA',report['existing_paper_response_score_strata'],structure,flush=True)
