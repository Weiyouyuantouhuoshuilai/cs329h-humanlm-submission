"""Historical HF train/validation data comparison. Pod-only; no test contents loaded."""
import os
os.nice(10)
from pathlib import Path
import requests,json,hashlib,concurrent.futures,collections,time,statistics
import pyarrow.parquet as pq
ROOT=Path('/workspace/cs329h-runpod');OUT=ROOT/'analysis/output/runpod/rq1/historical_training_audit';STORE=OUT/'historical_dataset_blobs';STORE.mkdir(exist_ok=True)
trees=json.loads((OUT/'dataset_historical_trees.json').read_text())
# Collapse identical complete manifests while preserving dates.
unique={}
for t in reversed(trees):
 signature=tuple((x['path'],x.get('lfs',{}).get('oid',x['oid'])) for x in t['files'])
 unique.setdefault(signature,t)
versions=list(unique.values())
current=next(t for t in trees if t['revision'].startswith('b560'))
known={}
base=Path('/workspace/humanlm-cache/huggingface/hub/datasets--snap-stanford--humanual-opinion/snapshots/26afa1a5cfbc2d4318be56ffe0851c29e1b38b81')
for f in current['files']:
 path=base/f['path']
 if path.is_file():known[f.get('lfs',{}).get('oid',f['oid'])]=path
jobs={}
for t in versions:
 for f in t['files']:
  if not ('/train-' in f['path'] or '/val-' in f['path']):continue
  sha=f.get('lfs',{}).get('oid',f['oid']);jobs.setdefault(sha,(t['revision'],f))
def get_file(item):
 sha,(rev,f)=item
 if sha in known:return sha,str(known[sha]),0
 dest=STORE/(sha+'.parquet')
 if dest.exists() and dest.stat().st_size==f['size']:return sha,str(dest),0
 url=f'https://huggingface.co/datasets/snap-stanford/humanual-opinion/resolve/{rev}/{f["path"]}'
 with requests.get(url,stream=True,timeout=(20,90)) as r:
  r.raise_for_status();h=hashlib.sha256();n=0
  with dest.with_suffix('.partial').open('wb') as w:
   for chunk in r.iter_content(2**20):w.write(chunk);h.update(chunk);n+=len(chunk)
 assert n==f['size'] and h.hexdigest()==sha,(rev,f['path'],n,h.hexdigest())
 dest.with_suffix('.partial').replace(dest);print('DOWNLOADED',f['path'],n,flush=True);return sha,str(dest),n
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:locations=list(pool.map(get_file,jobs.items()))
paths={sha:Path(path) for sha,path,n in locations};downloaded=sum(n for sha,path,n in locations)
print('FILES_READY',len(paths),downloaded,flush=True)
def norm(row):
 row=dict(row)
 for k in ['persona','prompt','metadata']:
  if isinstance(row.get(k),str):
   try:row[k]=json.loads(row[k])
   except ValueError:pass
 if isinstance(row.get('prompt'),list):
  for m in row['prompt']:
   if isinstance(m.get('metadata'),str):
    try:m['metadata']=json.loads(m['metadata'])
    except ValueError:pass
 return row
def digest(row):return hashlib.sha256(json.dumps(row,sort_keys=True,ensure_ascii=False,separators=(',',':'),default=str).encode()).hexdigest()
def ident(r):return tuple(str(r.get(k,'')) for k in ['post_id','user_id','turn_id','timestamp'])
allrows={};stats=[]
for t in versions:
 rev=t['revision'];allrows[rev]={};record={'revision':rev,'date':t['date'],'splits':{}}
 for split in ['train','val']:
  fs=[f for f in t['files'] if '/'+split+'-' in f['path']];rows=[]
  for f in fs:rows.extend(pq.read_table(paths[f.get('lfs',{}).get('oid',f['oid'])]).to_pylist())
  rs=[norm(r) for r in rows];allrows[rev][split]=rs
  persona=collections.Counter(type(r.get('persona')).__name__ for r in rs)
  record['splits'][split]={'rows':len(rs),'columns':sorted(rs[0]) if rs else [],'users':len({str(r.get('user_id')) for r in rs}),'posts':len({str(r.get('post_id')) for r in rs}),'mean_completion_words':statistics.mean(len(str(r.get('completion','')).split()) for r in rs) if rs else None,'persona_types':dict(persona)}
 stats.append(record);print('VERSION',json.dumps(record),flush=True)
cur=current['revision'];comparison=[]
for t in versions:
 rev=t['revision']
 for split in ['train','val']:
  old=allrows[rev][split];new=allrows[cur][split];oi=collections.defaultdict(list);ni=collections.defaultdict(list)
  for r in old:oi[ident(r)].append(r)
  for r in new:ni[ident(r)].append(r)
  shared=set(oi)&set(ni);changes=collections.Counter();fullsame=0;content_same=0;persona_same=0;checked=0
  for key in shared:
   if len(oi[key])!=1 or len(ni[key])!=1:continue
   a,b=oi[key][0],ni[key][0];checked+=1
   fullsame+=digest(a)==digest(b);persona_same+=digest(a.get('persona'))==digest(b.get('persona'))
   content_same+=digest({'prompt':a.get('prompt'),'completion':a.get('completion')})==digest({'prompt':b.get('prompt'),'completion':b.get('completion')})
   for field in set(a)|set(b):
    if digest(a.get(field))!=digest(b.get(field)):changes[field]+=1
  d={'old_revision':rev,'current_revision':cur,'split':split,'old_rows':len(old),'current_rows':len(new),'shared_unique_ids':len(shared),'old_only_ids':len(set(oi)-set(ni)),'current_only_ids':len(set(ni)-set(oi)),'singleton_pairs_checked':checked,'full_equal_pairs':fullsame,'persona_equal_pairs':persona_same,'prompt_and_completion_equal_pairs':content_same,'changed_fields':dict(changes)};comparison.append(d);print('COMPARE',json.dumps(d),flush=True)
subsets=[]
report={'no_test_contents_loaded':True,'downloaded_bytes':downloaded,'metadata_only_test_files':True,'versions':stats,'comparisons':comparison}
(OUT/'dataset_content_comparison.json').write_text(json.dumps(report,indent=2)+'\n');print('DONE',OUT/'dataset_content_comparison.json',flush=True)
