"""Compare embedded historical processed inputs against current native preprocessing; CPU-only."""
import os
os.nice(10)
from pathlib import Path
import json,sys,collections,hashlib,pyarrow.parquet as pq,itertools
ROOT=Path('/workspace/cs329h-runpod');sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.training_data import normalize,upstream_mapper
OUT=ROOT/'analysis/output/runpod/rq1/historical_training_audit';trees=json.loads((OUT/'dataset_historical_trees.json').read_text());old=next(x for x in trees if x['revision'].startswith('18f'));base=Path('/workspace/humanlm-cache/huggingface/hub/datasets--snap-stanford--humanual-opinion/snapshots/26afa1a5cfbc2d4318be56ffe0851c29e1b38b81');mapper,_=upstream_mapper();summary={}
def oldrows(split):
 for f in old['files']:
  if '/'+split+'-' not in f['path']:continue
  path=OUT/'historical_dataset_blobs'/(f['lfs']['oid']+'.parquet')
  for batch in pq.ParquetFile(path).iter_batches(batch_size=64,columns=['prompt','completion','post_id','user_id','persona']):yield from batch.to_pylist()
def currows(split):
 for f in sorted((base/'data').glob(split+'-*.parquet')):
  for batch in pq.ParquetFile(f).iter_batches(batch_size=64):yield from batch.to_pylist()
for split in ['train','val']:
 counts=collections.Counter();delta_signatures=collections.Counter();names=collections.Counter();fn=mapper.make_map_fn(split)
 for i,(a,b) in enumerate(itertools.zip_longest(oldrows(split),currows(split))):
  assert a is not None and b is not None
  current=fn(normalize(b),i);oldprompt=json.loads(a['prompt']);newprompt=current['prompt'];counts['rows']+=1
  counts['same_ordered_post_user_truth']+=a['post_id']==b['post_id'] and a['user_id']==b['user_id'] and a['completion']==b['completion']
  counts['exact_persona_string_equal']+=a['persona']==b['persona'];counts['same_message_count']+=len(oldprompt)==len(newprompt)
  counts['same_system_before_augmentation']+=oldprompt[0]['content']==newprompt[0]['content']
  replaced=oldprompt[0]['content'].replace('<the actual written comment or reply text provided by the user.>',"<HUMAN's actual written comment or reply text.>")
  counts['same_system_after_known_placeholder_substitution']+=replaced==newprompt[0]['content']
  counts['same_context_content_roles']+=len(oldprompt)==len(newprompt) and all(x.get('content')==y.get('content') and x.get('role')==y.get('role') for x,y in zip(oldprompt[1:],newprompt[1:]))
  changed_names=sum(x.get('name')!=y.get('name') for x,y in zip(oldprompt[1:],newprompt[1:]))
  counts['rows_with_context_name_changes']+=changed_names>0;counts['context_name_changes']+=changed_names;counts['context_messages']+=len(oldprompt)-1
  counts['old_HUMAN_new_not']+=sum(x.get('name')=='HUMAN' and y.get('name')!='HUMAN' for x,y in zip(oldprompt[1:],newprompt[1:]))
  counts['new_HUMAN_old_not']+=sum(y.get('name')=='HUMAN' and x.get('name')!='HUMAN' for x,y in zip(oldprompt[1:],newprompt[1:]))
  counts['target_HUMAN_name_mismatch']+=sum((x.get('name')=='HUMAN')!=(y.get('name')=='HUMAN') for x,y in zip(oldprompt[1:],newprompt[1:]))
  # Augmented training replaces the system prompt in both old/new dataset; same system files/personas/name.
  old_aug=[{**oldprompt[0],'content':'SAME_AUGMENTED_SYSTEM'},*oldprompt[1:]];new_aug=[{**newprompt[0],'content':'SAME_AUGMENTED_SYSTEM'},*newprompt[1:]]
  counts['augmented_equal_except_context_names']+=len(old_aug)==len(new_aug) and all({k:v for k,v in x.items() if k!='name'}=={k:v for k,v in y.items() if k!='name'} for x,y in zip(old_aug,new_aug))
 summary[split]=dict(counts);print('RESULT',split,json.dumps(dict(counts)),flush=True)
report={'historical_revision':old['revision'],'current_revision':'26afa1a5cfbc2d4318be56ffe0851c29e1b38b81','counts':summary,'interpretation':'The historical processed snapshot differs in a response-placeholder line before augmentation and in context participant names. Old and new augmented training replace the system prompt with identical native files, so that placeholder difference is overwritten on that path. Participant names remain a concrete consumed-input difference. This public snapshot has no manifest proving it was the exact input used for the released checkpoint.','no_test_contents_loaded':True}
(OUT/'historical_processed_prompt_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
