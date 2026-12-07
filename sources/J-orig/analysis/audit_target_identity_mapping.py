"""Read-only proof and scope of target-user identity mismatch in public raw data."""
import os
os.nice(10)
import json,csv,collections,itertools
from pathlib import Path
import pyarrow.parquet as pq
from datasets import Dataset
ROOT=Path('/workspace/cs329h-runpod');OUT=ROOT/'analysis/output/runpod/rq1/historical_training_audit';trees=json.loads((OUT/'dataset_historical_trees.json').read_text());old=next(x for x in trees if x['revision'].startswith('18f'));base=Path('/workspace/humanlm-cache/huggingface/hub/datasets--snap-stanford--humanual-opinion/snapshots/26afa1a5cfbc2d4318be56ffe0851c29e1b38b81')
def olds(split):
 for f in old['files']:
  if '/'+split+'-' not in f['path']:continue
  q=OUT/'historical_dataset_blobs'/(f['lfs']['oid']+'.parquet')
  for batch in pq.ParquetFile(q).iter_batches(batch_size=64,columns=['prompt','metadata','post_id','user_id','completion']):yield from batch.to_pylist()
def curs(split):
 for f in sorted((base/'data').glob(split+'-*.parquet')):
  for batch in pq.ParquetFile(f).iter_batches(batch_size=64,columns=['prompt','post_id','user_id','completion']):yield from batch.to_pylist()
report={'scope':'Historical processed snapshot versus public raw identifiers and current mapper comparison; no mutations, no model calls','split_counts':{},'provenance_caveat':'No public run manifest proves this processed snapshot is exactly what produced the released175weights. Its own target_user_id/context names provide an independent identity crosscheck.'};affected={};rowsmap={}
for split in ['train','val']:
 counts=collections.Counter();bad=set();rowsmap[split]=[]
 for idx,(a,b) in enumerate(itertools.zip_longest(olds(split),curs(split))):
  assert a is not None and b is not None
  assert (a['post_id'],a['user_id'],a['completion'])==(b['post_id'],b['user_id'],b['completion'])
  oldp=json.loads(a['prompt']);rawp=json.loads(b['prompt']);original=json.loads(a['metadata'])['target_user_id'];counts['rows']+=1
  assert len(oldp)==len(rawp)+1
  lost=0
  for oldmsg,rawmsg in zip(oldp[1:],rawp):
   assert oldmsg['content']==rawmsg['content']
   meta=json.loads(rawmsg['metadata']) if isinstance(rawmsg['metadata'],str) else rawmsg['metadata'];author=meta['author'];cur_is_target=b['user_id']==author
   counts['current_raw_id_matches_context_author']+=cur_is_target
   if oldmsg.get('name')=='HUMAN':
    counts['historical_target_comment_markers']+=1
    counts['historical_marker_author_matches_original_target']+=author==original
    counts['historical_marker_author_differs_public_user_id']+=author!=b['user_id']
    if not cur_is_target:lost+=1
  if lost:bad.add(idx);counts['rows_losing_target_history_marker']+=1;counts['lost_target_history_markers']+=lost
  rowsmap[split].append((b['post_id'],b['user_id'],b['completion']))
 affected[split]=bad;report['split_counts'][split]=dict(counts);print('IDENTITY',split,json.dumps(dict(counts)),flush=True)
selection=Dataset.from_dict({'idx':list(range(len(rowsmap['train'])))}).shuffle(seed=42,keep_in_memory=True).select(range(len(rowsmap['train'])//2))['idx']
report['frozen_training_subset']={'rows':len(selection),'affected_rows':sum(i in affected['train'] for i in selection)}
panel=json.loads((ROOT/'data/validation_panel_500.json').read_text());flags={}
for row in panel:
 idx=row['source_row'];assert rowsmap['val'][idx]==(row['post_id'],row['user_id'],row['completion']);flags[row['sample_id']]=idx in affected['val']
report['fixed500_panel']={'rows':len(panel),'affected_rows':sum(flags.values()),'unaffected_rows':len(panel)-sum(flags.values())}
with (OUT/'fixed500_identity_flags.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['sample_id','loses_target_history_marker']);w.writerows((k,int(v)) for k,v in flags.items())
def aggregate(file,modelcol,fields):
 groups=collections.defaultdict(lambda:collections.defaultdict(float))
 with file.open() as f:
  for r in csv.DictReader(f):
   key=(r[modelcol],flags[r['sample_id']]);g=groups[key];g['n']+=1
   for col in fields:g[col]+=float({'True':1.,'False':0.}.get(r[col],r[col]))
 return [{'model':m,'affected':flag,'n':int(g['n']),**{col:g[col]/g['n'] for col in fields}} for (m,flag),g in groups.items()]
(OUT/'target_identity_mapping_audit.json').write_text(json.dumps(report,indent=2)+'\n')
report['existing_direct_C_stratified']=aggregate(ROOT/'analysis/output/runpod/rq1/error_attribution/per_output_features.csv','target',['words','score','over15'])
report['existing_official_control_stratified']=aggregate(ROOT/'analysis/output/runpod/rq1/official_checkpoint_control/behavior_features.csv','model',['words','over15'])
report['interpretation']='Confirmed public raw-data/mapper compatibility defect: direct equality of anonymous top-level user_id and a different context author identifier drops all independently verified own-history HUMAN markers. Scope is measured; stratification is observational, not a causal repair experiment. No configuration/data repair or new Judge calls were performed.'
(OUT/'target_identity_mapping_audit.json').write_text(json.dumps(report,indent=2)+'\n');print('SUBSET_AND_PANEL',report['frozen_training_subset'],report['fixed500_panel'],flush=True)
print('STRATA',[r for r in report['existing_direct_C_stratified'] if r['model'] in ['base','checkpoint_25','checkpoint_175','checkpoint_276']],flush=True);print('OFFICIAL_STRATA',report['existing_official_control_stratified'],flush=True)
