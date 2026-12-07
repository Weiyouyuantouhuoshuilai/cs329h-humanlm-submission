"""Bounded evaluation shards; each reuses the unchanged native scoring path and shared ledger."""
import copy,threading
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from .io import digest,read_json,read_jsonl,write_json
from .research_scoring import score_existing,score_jobs
from .protocol import STATES
from .budget import BudgetExceeded

def score_parallel(manifest,requests,generations,samples,judge,*,recipe,out,complete,workers=8):
    if type(workers) is not int or not 1<=workers<=8:raise ValueError('Bounded1-8 evaluation workers required')
    out=Path(out);expected={j['score_key'] for j in score_jobs(manifest,requests,generations,samples,judge)}
    n=min(workers,len(samples));stop=threading.Event();parts=[]
    if not n:raise ValueError('No evaluation samples')
    def bounded_complete(*args):
        if stop.is_set():raise BudgetExceeded('Stopped after another scoring shard failed')
        return complete(*args)
    for i in range(n):
        selected=samples[i::n];ids={s['sample_id'] for s in selected};req=[q for q in requests if q['sample_id'] in ids];gens=[g for g in generations if g['sample_id'] in ids]
        m=copy.deepcopy(manifest);m.update(sample_count=len(selected),request_count=len(req),requests_sha256=digest(req));m['protocol']['panel_sha256']=digest(selected)
        folder=out/'shards'/str(i);folder.mkdir(parents=True,exist_ok=True)
        lineage={'parent_manifest_sha256':digest(manifest),'shard':i,'workers':n,'shard_manifest_sha256':digest(m)}
        if (folder/'lineage.json').exists() and read_json(folder/'lineage.json')!=lineage:raise ValueError('Evaluation shard allocation changed')
        write_json(folder/'lineage.json',lineage);parts.append((m,req,gens,selected,folder))
    def work(part):
        m,req,gens,selected,folder=part
        try:return score_existing(m,req,gens,selected,judge,recipe=recipe,out=folder,complete=bounded_complete,max_attempts=5)
        except Exception:stop.set();raise
    summaries=[]
    with ThreadPoolExecutor(max_workers=n) as pool:
        futures=[pool.submit(work,p) for p in parts]
        try:
            for future in as_completed(futures):
                summaries.append(future.result());write_json(out/'score_progress.json',{'completed_shards':len(summaries),'shards':n,'accepted_from_completed_shards':sum(s['accepted'] for s in summaries),'requested':len(expected)})
        except Exception:
            stop.set()
            for f in futures:f.cancel()
            raise
    rows=[row for *_,folder in parts for row in read_jsonl(folder/'scores.jsonl')]
    keys=[row['score_key'] for row in rows]
    if len(keys)!=len(set(keys)) or not set(keys)<=expected:raise ValueError('Duplicate/unexpected sharded score')
    (out/'scores.jsonl').write_text(''.join(__import__('json').dumps(row)+'\n' for row in rows))
    result={'requested':len(expected),'accepted':len(rows),'missing':len(expected)-len(rows),'missing_not_zero':True,'workers':n,'metrics':{}}
    for metric,names in [('response',['response']),('response_states',list(STATES))]:
        subset=[r for r in rows if r['metric']==metric and r['status']=='ok']
        result['metrics'][metric]={name:{'mean':sum(r['scores'][name] for r in subset)/len(subset) if subset else None,'n':len(subset)} for name in names}
    write_json(out/'summary.json',result);return result
