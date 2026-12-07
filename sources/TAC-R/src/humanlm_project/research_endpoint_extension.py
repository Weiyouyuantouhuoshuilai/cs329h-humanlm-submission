"""Same-stage fixed500 extension: exact first100 reuse, two GPU calls, one API ledger owner."""
import json,os,time,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from .io import read_json,read_jsonl,write_json,digest
from .budget import Ledger,BudgetExceeded
from .protocol import STATES

RECIPE=Path('/workspace/recipe')

def guard(spec,extension):
    from .research_endpoint import scope
    root=scope(spec)
    if extension.get('approved') is not True or extension.get('parent_spec_sha256')!=digest(spec):raise PermissionError('Explicit matching full500 extension required')
    if extension.get('stage_id')!=spec['stage_id'] or extension.get('panel_size')!=500 or extension.get('reuse_first100') is not True or extension.get('total_cap_usd')!=100:raise PermissionError('Extension scope mismatch')
    if extension.get('deadline_unix')!=spec['deadline_unix'] or time.time()>=extension['deadline_unix']:raise BudgetExceeded('Original stage deadline unchanged')
    if extension.get('gpu_concurrency')!=2 or extension.get('judge_workers')!=12 or extension.get('judge_rpm')!=120 or extension.get('score_chunk_samples')!=50:raise ValueError('Unexpected extension resource ceiling')
    p=root/'extension500_authorized.json'
    if p.exists() and read_json(p)!=extension:raise ValueError('Existing extension authorization changed')
    write_json(p,extension);return root

def progress(root,phase,**values):
    value={'phase':phase,'updated_unix':time.time(),**values}
    write_json(root/'extension500_status.json',value);print(json.dumps(value),flush=True)

def frozen_json(path,value):
    if path.exists():
        if read_json(path)!=value:raise ValueError('Frozen full500 preparation changed: '+str(path))
    else:write_json(path,value)

def seed_exhausted_attempts(out,old,keys):
    """Keep original attempt ceiling for missing scores; never silently buy retries."""
    imports=[row for row in read_jsonl(old/'score_attempts.jsonl') if row['score_key'] in keys]
    marker=out/'imported_first100_attempts.json'
    identity={'keys':sorted(keys),'attempts_sha256':digest(imports),'count':len(imports)}
    if marker.exists():
        if read_json(marker)!=identity:raise ValueError('Imported attempt identity changed')
        return
    out.mkdir(parents=True,exist_ok=True)
    destination=out/'score_attempts.jsonl'
    if destination.exists():raise ValueError('Unmarked existing score attempts; reconcile before reuse')
    for row in imports:
        src=old/'judge_raw'/(row['attempt_id']+'.json')
        if not src.is_file():raise ValueError('Original paid missing-attempt response absent')
        dst=out/'judge_raw'/src.name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
    destination.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in imports))
    write_json(marker,identity)

def prepare(root,spec,extension):
    from .identity import configure_manifest
    from .research_evaluation import requests_for,generation_manifest,reusable_generations
    configure_manifest(root/'restored/data/identity/manifest.json')
    samples=read_json(root/'samples500.json');eligibility=read_json(root/'common_eligibility.json')
    if len(samples)!=500 or eligibility['excluded_sample_ids'] or eligibility['eligible_sample_ids']!=[s['sample_id'] for s in samples]:raise ValueError('Full fixed500 eligibility/order changed')
    paths={};counts={}
    for name in ('Q','H'):
        old=root/'v100'/name;previous=read_json(old/'manifest.json');model=previous['model']
        proof=read_json(root/(name+'.model_verified.json'))
        if proof['status']!='passed' or model['revision']!=spec['models'][name]['revision'] or proof['revision']!=model['revision']:raise ValueError('Fixed public model verification missing')
        if read_json(old/'samples.json')!=samples[:100]:raise ValueError('Full panel first100 differ from frozen completed panel')
        proto,requests=requests_for(samples,model,split='validation',recipe=RECIPE,tasks=['response',*STATES])
        reused=reusable_generations(requests,read_jsonl(old/'generations.jsonl'))
        if len(reused)!=700:raise ValueError('Must reuse all700 original generations per model')
        m=generation_manifest(target=name+'500',model=model,protocol=proto,requests=requests,sample_count=500,deadline_unix=spec['deadline_unix'])
        out=root/'v500'/name;out.mkdir(parents=True,exist_ok=True)
        frozen_json(out/'manifest.json',m);frozen_json(out/'samples.json',samples)
        p=out/'generation_requests.jsonl'
        if p.exists():
            if read_jsonl(p)!=requests:raise ValueError('Frozen full500 request file changed')
        else:p.write_text(''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in requests))
        p=out/'generations.jsonl'
        if not p.exists():p.write_text(''.join(json.dumps(g,ensure_ascii=False)+'\n' for g in reused))
        existing=reusable_generations(requests,read_jsonl(p))
        if len(existing)!=len(read_jsonl(p)):raise ValueError('Invalid/incomplete-status full500 cached generation')
        frozen_json(out/'first100_reuse.json',{'generation_count':700,'source':str(old),'cache_keys_sha256':digest([g['cache_key'] for g in reused]),'source_manifest_sha256':digest(previous)})
        paths[name]=str(out/'manifest.json');counts[name]={'reused_generations':700,'total_generations':3500,'remaining_generations':3500-len(existing)}
    result={'manifests':paths,'counts':counts,'panel_size':500,'judge_nominal_total':8000,'judge_nominal_additional':6400}
    frozen_json(root/'extension500_preparation.json',result) if not (root/'extension500_preparation.json').exists() else None
    return result

def score_and_analyze(root,spec,extension,volume):
    from .identity import configure_manifest
    from .research_scoring import score_existing,score_jobs
    from .research_endpoint_analysis import endpoint_comparison,output_diagnostics,gpu_diagnostics
    from anthropic_transport import complete
    configure_manifest(root/'restored/data/identity/manifest.json')
    judge={'model':'anthropic/claude-haiku-4.5','canonical_model':'anthropic/claude-4.5-haiku-20251001','upstream_provider':'Anthropic','max_tokens':4096,'input_usd_per_million':1,'output_usd_per_million':5,'temperature':0}
    os.environ.update(HUMANLM_RUN_DIR=str(root/'api'),HUMANLM_API_LEDGER=str(root/'stage_budget.json'),HUMANLM_GLOBAL_API_CAP='100',HUMANLM_GLOBAL_API_MAX_REQUESTS='10000',HUMANLM_API_RATE_STATE=str(root/'api/rate_state.json'),HUMANLM_EVALUATION_DEADLINE_UNIX=str(spec['deadline_unix']),HUMANLM_EVALUATION_RPM=str(extension['judge_rpm']))
    # Raise only the explicit client-side60RPM setting; preserve prior requests and any cooldown.
    from .api_throttle import _change,gate_path
    def configure_rate(state):
        item=state.setdefault('direct/claude-haiku-4-5-20251001',{'requests':[],'blocked_until':0})
        item['rpm']=extension['judge_rpm']
    _change(gate_path(root/'api'),configure_rate)
    tasks=[];datasets={};generations={};reuse_counts={} 
    for name in ('Q','H'):
        out=root/'v500'/name;old=root/'v100'/name;m=read_json(out/'manifest.json');req=read_jsonl(out/'generation_requests.jsonl');gens=read_jsonl(out/'generations.jsonl');samples=read_json(out/'samples.json')
        if len(gens)!=3500 or len({g['cache_key'] for g in gens})!=3500:raise ValueError('Incomplete endpoint inference')
        all_jobs=score_jobs(m,req,gens,samples,judge);old_scores=read_json(old/'combined_scores.json');old_keys={x['score_key'] for x in old_scores}
        selected={j['score_key'] for j in all_jobs}
        if len(old_scores)!=len(old_keys) or not old_keys.issubset(selected):raise ValueError('Original accepted score identity changed')
        reuse_counts[name]=len(old_scores);datasets[name]=samples;generations[name]=gens
        for task in ['response',*STATES]:
            for start in range(0,500,extension['score_chunk_samples']):
                chosen=samples[start:start+extension['score_chunk_samples']];ids={s['sample_id'] for s in chosen}
                q=[q for q in req if q['task']==task and q['sample_id'] in ids];g=[g for g in gens if g['task']==task and g['sample_id'] in ids]
                shard={**m,'requests_sha256':digest(q),'request_count':len(q)};directory=out/'scoring'/(task+'_'+str(start).zfill(3))
                missing={j['score_key'] for j in all_jobs if j['metric'] in (['response','response_states'] if task=='response' else ['direct_'+task]) and j['generation']['sample_id'] in ids and j['score_key'] not in old_keys}
                # Only first100 can have earlier paid attempts; imports for new jobs are empty.
                seed_exhausted_attempts(directory,old/'scoring'/task,missing)
                tasks.append((name,task,start,shard,q,g,chosen,directory,old_scores))
    if digest(datasets['Q'])!=digest(datasets['H']):raise ValueError('Paired full500 panels differ')
    order={name:i for i,name in enumerate(['response',*STATES])}
    tasks.sort(key=lambda t:(order[t[1]],t[2],t[0]))
    progress(root,'scoring500',total_shards=len(tasks),reused_accepted_scores=reuse_counts,judge_workers=extension['judge_workers'],judge_rpm=extension['judge_rpm']);volume.commit()
    def score(t):
        name,task,start,m,req,gens,samples,out,reuse=t
        if time.time()>=extension['deadline_unix']:raise BudgetExceeded('Original stage deadline reached')
        result=score_existing(m,req,gens,samples,judge,recipe=RECIPE,out=out,complete=complete,max_attempts=5,reusable_scores=reuse)
        return name,task,start,result
    completed=0
    try:
        with ThreadPoolExecutor(max_workers=extension['judge_workers']) as pool:
            futures=[pool.submit(score,t) for t in tasks]
            for f in as_completed(futures):
                name,task,start,result=f.result();completed+=1
                progress(root,'scoring500',completed_shards=completed,total_shards=len(tasks),last_model=name,last_task=task,last_chunk_start=start,last_accepted=result['accepted'],last_missing=result['missing']);volume.commit()
    finally:volume.commit()
    results={}
    for name in ('Q','H'):
        results[name]=[row for t in tasks if t[0]==name for row in read_jsonl(t[7]/'scores.jsonl')]
        write_json(root/'v500'/name/'combined_scores.json',results[name])
    progress(root,'analyzing500');volume.commit()
    analysis=endpoint_comparison(results['Q'],results['H'],datasets['Q'])
    analysis['output_diagnostics']={name:output_diagnostics(generations[name],500) for name in ('Q','H')}
    analysis['gpu_diagnostics']={name:gpu_diagnostics((root/'v500'/name/'gpu_samples.csv').read_text()) for name in ('Q','H')}
    analysis['first100_reused']={'generations_each':700,'accepted_scores':reuse_counts,'original_exhausted_attempts_preserved':True}
    ledger=Ledger(root/'stage_budget.json',limit=100,reserve=0,strict_limit=True).snapshot();entries=ledger['entries']
    analysis['budget']={'committed_including_compute_storage_reservations':sum(e['actual_usd'] if e.get('actual_usd') is not None else e['reserved_usd'] for e in entries),'api_actual_usd':sum(e.get('actual_usd') or 0 for e in entries if e['kind']=='judge_direct'),'api_attempts':sum(e['kind']=='judge_direct' for e in entries)}
    write_json(root/'v500/endpoint_summary.json',analysis)
    lines=['# Public Base vs released175: full fixed500','', 'Same protocol as initial100; exact generation/score reuse. Differences H minus Q.','', '|Metric|Base paired|Released175 paired|Difference|User95%CI|Post95%CI|Paired n|','|---|---:|---:|---:|---|---|---:|']
    for label,v in analysis['metrics'].items():
        def fmt(x):return 'missing' if x is None else f'{x:.5f}'
        lines.append('|'+label+'|'+fmt(v['Q_paired_mean'])+'|'+fmt(v['H_paired_mean'])+'|'+fmt(v['difference_left_minus_right'])+'|'+str(v['user_cluster_95_ci'])+'|'+str(v.get('post_cluster_95_ci'))+'|'+str(v['paired_n'])+'|')
    lines+=['','R=overall response; S=states embodied in response; D=independently elicited direct states. D is not the Blog S curve. Intervals are marginal exploratory intervals; two endpoints do not identify training dynamics or causality. Technical missing values are never zero-filled.','',json.dumps(analysis['budget'])]
    (root/'v500/REPORT.md').write_text('\n'.join(lines)+'\n')
    progress(root,'completed500',summary_path=str(root/'v500/endpoint_summary.json'),budget=analysis['budget']);volume.commit();return analysis

def run(spec,extension,volume,generate):
    import modal
    volume.reload();root=guard(spec,extension)
    ledger=Ledger(root/'stage_budget.json',limit=100,reserve=0,strict_limit=True)
    snapshot=ledger.snapshot()
    if not all(any(e['key']==key and e['reserved_usd']==amount for e in snapshot['entries']) for key,amount in [('modal_gpu_compute',15),('modal_cpu_setup_scoring',10),('incremental_storage_transfer',5)]):raise BudgetExceeded('Original shared compute/storage reservations missing')
    try:
        progress(root,'preparing500');volume.commit();prep=prepare(root,spec,extension);volume.commit()
        calls={}
        for name in ('Q','H'):
            path=prep['manifests'][name];m=read_json(path);receipt=Path(path).parent/'gpu_call.json'
            if receipt.exists():
                record=read_json(receipt)
                if record.get('manifest_sha256')!=digest(m) or not record.get('call_id'):raise ValueError('Uncertain or mismatched full500 GPU submission')
                calls[name]=(record['call_id'],modal.FunctionCall.from_id(record['call_id']))
            else:
                write_json(receipt,{'state':'submission_inflight','call_id':None,'manifest_sha256':digest(m)});volume.commit()
                call=generate.spawn(path,digest(m));cid=call.object_id
                write_json(receipt,{'state':'submitted','call_id':cid,'manifest_sha256':digest(m)});volume.commit();calls[name]=(cid,call)
        progress(root,'generating500_parallel',gpu_calls={k:v[0] for k,v in calls.items()},reused_generations_each=700,additional_generations_each=2800);volume.commit()
        pending=dict(calls)
        while pending:
            guard(spec,extension)
            for name,(cid,call) in list(pending.items()):
                try:result=call.get(timeout=2)
                except modal.exception.FunctionTimeoutError:raise RuntimeError('GPU timeout; preserve existing evidence and receipts')
                except TimeoutError:continue
                volume.reload();root=guard(spec,extension);write_json(root/'v500'/name/'gpu_result.json',result);volume.commit();del pending[name]
                progress(root,'generating500_parallel',finished_model=name,pending_models=list(pending),result=result);volume.commit()
        return score_and_analyze(root,spec,extension,volume)
    except BaseException as exc:
        progress(root,'stopped500',error_type=type(exc).__name__,reason=str(exc)[:300]);volume.commit()
        # If the coordinator fails, do not leave a still-running child spending unnoticed.
        for name,(cid,call) in locals().get('calls',{}).items():
            if 'pending' not in locals() or name in pending:call.cancel(terminate_containers=True)
        raise
