"""Scoped Modal-only public Q/H endpoint stage; never runs training/test."""
import hashlib,json,os,tarfile,time
from pathlib import Path
from .io import digest,read_json,write_json,read_jsonl
from .budget import Ledger,BudgetExceeded
ROOT=Path('/workspace/humanlm-cache/research')
RECIPE=Path('/workspace/recipe')

def scope(spec):
    if os.environ.get('HUMANLM_ENDPOINT_BACKEND')!='modal':raise RuntimeError('Raw endpoint assets must stay on Modal')
    if not spec.get('approved') or spec['stage_id']!='rq1-public-qh-20261130' or spec['budget_proposal_usd']['total']!=100:raise PermissionError('Explicit endpoint authorization required')
    if time.time()>=spec['deadline_unix']:raise BudgetExceeded('Endpoint stage deadline reached')
    if spec['initial_panel_size']!=100 or spec['maximum_panel_size']!=500 or spec['panel']['split']!='validation':raise ValueError('Frozen initial100 validation scope required')
    root=ROOT/spec['stage_id'];root.mkdir(parents=True,exist_ok=True)
    p=root/'authorized_spec.json'
    if p.exists() and read_json(p)!=spec:raise ValueError('Stage authorization changed')
    write_json(p,spec)
    return root

def status(root,phase,**values):
    write_json(root/'status.json',{'phase':phase,'updated_unix':time.time(),**values})
    print(json.dumps({'phase':phase,**values},ensure_ascii=False),flush=True)

def restore_selected(root):
    from huggingface_hub import hf_hub_download
    index=read_json('/workspace/assets_archive.json')['audit'];contents=read_json(root/'backup_contents.json')['files']
    wanted=['data/identity/manifest.json','data/identity/evaluation.json','data/identity/train.json','data/validation_panel_500.json','configs/validation_manifest.json']
    if all((root/'restored'/name).is_file() for name in wanted):
        for name in wanted:
            data=(root/'restored'/name).read_bytes()
            if hashlib.sha256(data).hexdigest()!=contents[name]['sha256']:raise ValueError('Restored evidence changed')
        return
    found=set()
    for name,meta in index['files'].items():
        archive=Path(hf_hub_download(index['repo_id'],index['path']+'/'+name,repo_type='dataset',revision=index['revision'],token=os.environ['HF_TOKEN'],local_dir=root/'archive'))
        with archive.open('rb') as stream:h=hashlib.file_digest(stream,'sha256').hexdigest()
        if archive.stat().st_size!=meta['bytes'] or h!=meta['sha256']:raise ValueError('Pinned archive integrity failure')
        with tarfile.open(archive,'r|gz') as tf:
            for member in tf:
                rel=member.name.removeprefix('./')
                if not member.isfile() or rel not in wanted:continue
                if member.size!=contents[rel]['bytes'] or member.size>30*1024**2:raise ValueError('Unexpected selected evidence size')
                data=tf.extractfile(member).read()
                if hashlib.sha256(data).hexdigest()!=contents[rel]['sha256']:raise ValueError('Selected evidence checksum mismatch')
                p=root/'restored'/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);found.add(rel)
    if found!=set(wanted):raise ValueError('Required panel/identity evidence absent from frozen archives')

def verify_cached_model(root,name,spec):
    from huggingface_hub import HfApi
    source=spec['models'][name];path=Path('/workspace/humanlm-cache'+source['cached_path'])
    receipt=root/(name+'.model_verified.json')
    api=HfApi(token=os.environ['HF_TOKEN']);info=api.model_info(source['repository'],revision=source['revision'],files_metadata=True)
    if info.sha!=source['revision']:raise ValueError('Model revision resolution mismatch')
    records={}
    for item in info.siblings:
        rel=item.rfilename
        if not (rel.endswith('.safetensors') or rel in ('config.json','generation_config.json','model.safetensors.index.json','tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','added_tokens.json','chat_template.jinja','special_tokens_map.json')):continue
        p=path/rel
        if not p.is_file() or p.is_symlink():raise ValueError('Missing/unsafe cached model file: '+rel)
        lfs=item.lfs
        with p.open('rb') as stream:
            if lfs:
                h=hashlib.file_digest(stream,'sha256').hexdigest();expected=lfs.sha256;algorithm='sha256'
            else:
                hobj=hashlib.sha1();hobj.update(('blob '+str(p.stat().st_size)+'\0').encode())
                for block in iter(lambda:stream.read(1024**2),b''):hobj.update(block)
                h=hobj.hexdigest();expected=item.blob_id;algorithm='git_blob_sha1'
        if h!=expected or p.stat().st_size!=item.size:raise ValueError('Cached model differs from fixed public revision: '+rel)
        records[rel]={'bytes':p.stat().st_size,'hash':h,'algorithm':algorithm}
    if not any(n.endswith('.safetensors') for n in records) or 'tokenizer.json' not in records:raise ValueError('Incomplete public model inventory')
    result={'status':'passed','repository':source['repository'],'revision':info.sha,'path':str(path),'files':records}
    write_json(receipt,result);return {'repository':source['repository'],'revision':info.sha,'path':str(path)}

def prepare(spec,volume):
    volume.reload();root=scope(spec);status(root,'restoring_identity_and_historical_panel');volume.commit()
    restore_selected(root)
    from .identity import configure_manifest
    configure_manifest(root/'restored/data/identity/manifest.json')
    samples=read_json(root/'restored/data/validation_panel_500.json')
    if len(samples)!=500:raise ValueError('Historical panel must contain500 rows')
    import pandas as pd
    panel=Path('/workspace/humanlm-cache'+spec['panel']['source_modal_path']);mapped=pd.read_parquet(panel)
    if len(mapped)!=500:raise ValueError('Mapped/raw historical panel size mismatch')
    for i,s in enumerate(samples):
        row=mapped.iloc[i];extra=row['extra_info']
        if str(extra['target_user_id'])!=str(s['user_id']) or str(extra['post_id'])!=str(s['post_id']) or row['reward_model']['ground_truth']!=s['completion']:raise ValueError('Historical panel row order/provenance mismatch')
        context=json.loads(s['prompt']) if isinstance(s['prompt'],str) else s['prompt']
        if [m['content'] for m in row['prompt']][1:]!=[m['content'] for m in context]:raise ValueError('Historical context content mismatch')
        if 'row_hash' not in s:s['row_hash']=digest(s)
        if 'sample_id' not in s:s['sample_id']=digest({'historical_panel_sha256':'8e62c6b03320e67bafc2d1e53ec31dd93d617ae866cd8bbf96c6ee483658e877','row':i,'row_hash':s['row_hash']})
    models={}
    for name in ('Q','H'):
        status(root,'verifying_cached_model',model=name);volume.commit();models[name]=verify_cached_model(root,name,spec)
    from .research_evaluation import requests_for,generation_manifest
    from .protocol import STATES
    from transformers import AutoTokenizer
    from .identity_mode import canonicalize_target_authors
    tasks=['response',*STATES];all_requests={};protocols={};eligibility={s['sample_id']:True for s in samples};maxima={}
    for name,model in models.items():
        proto,req=requests_for(samples,model,split='validation',recipe=RECIPE,tasks=tasks)
        tok=AutoTokenizer.from_pretrained(model['path'],local_files_only=True,trust_remote_code=False)
        lengths=[len(ids) for ids in tok([q['prompt'] for q in req],add_special_tokens=False)['input_ids']]
        for q,n in zip(req,lengths):
            eligibility[q['sample_id']] &= n<=5120
            maxima[name+'/'+q['task']]=max(maxima.get(name+'/'+q['task'],0),n)
        all_requests[name]=req;protocols[name]=proto
    write_json(root/'samples500.json',samples)
    write_json(root/'common_eligibility.json',{'eligible_sample_ids':[s['sample_id'] for s in samples if eligibility[s['sample_id']]],'excluded_sample_ids':[s['sample_id'] for s in samples if not eligibility[s['sample_id']]],'max_prompt_tokens':maxima,'source_count':500,'historical_order_preserved':True})
    chosen=[s for s in samples[:spec['initial_panel_size']] if eligibility[s['sample_id']]]
    if not chosen:raise ValueError('No common eligible initial samples')
    ids={s['sample_id'] for s in chosen};paths={}
    for name,model in models.items():
        protocol=protocols[name];protocol['panel_sha256']=digest(chosen)
        requests=[q for q in all_requests[name] if q['sample_id'] in ids]
        manifest=generation_manifest(target=name+'100',model=model,protocol=protocol,requests=requests,sample_count=len(chosen),deadline_unix=spec['deadline_unix'])
        directory=root/'v100'/name;directory.mkdir(parents=True,exist_ok=True)
        for filename,value in [('manifest.json',manifest),('samples.json',chosen)]:
            p=directory/filename
            if p.exists() and read_json(p)!=value:raise ValueError('Frozen endpoint bundle changed')
            write_json(p,value)
        requestfile=directory/'generation_requests.jsonl'
        if requestfile.exists() and read_jsonl(requestfile)!=requests:raise ValueError('Frozen endpoint requests changed')
        requestfile.write_text(''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in requests))
        paths[name]=str(directory/'manifest.json')
    def authors(context):
        context=json.loads(context) if isinstance(context,str) else context
        return [(json.loads(m['metadata']) if isinstance(m['metadata'],str) else m['metadata']).get('author') for m in context]
    changed=sum(authors(s['prompt'])!=authors(canonicalize_target_authors(s,split='evaluation')['prompt']) for s in chosen)
    result={'manifests':paths,'selected':len(chosen),'source_first_rows':100,'excluded_first100':100-len(chosen),'identity_changed_in_first100':changed,'requests_each':len(chosen)*7,'nominal_judge_calls':len(chosen)*16,'models_verified':list(models),'protocol_identity_hashes':{k:digest(v) for k,v in protocols.items()}}
    write_json(root/'preparation.json',result);status(root,'prepared',**result);volume.commit();return result

def score_and_analyze(spec,volume):
    volume.reload();root=scope(spec)
    from concurrent.futures import ThreadPoolExecutor,as_completed
    from .identity import configure_manifest
    configure_manifest(root/'restored/data/identity/manifest.json')
    from .research_scoring import score_existing
    from .research_endpoint_analysis import endpoint_comparison,output_diagnostics
    import sys
    if '/workspace/evaluation' not in sys.path:sys.path.insert(0,'/workspace/evaluation')
    from anthropic_transport import complete
    judge={'model':'anthropic/claude-haiku-4.5','canonical_model':'anthropic/claude-4.5-haiku-20251001','upstream_provider':'Anthropic','max_tokens':4096,'input_usd_per_million':1,'output_usd_per_million':5,'temperature':0}
    os.environ.update(HUMANLM_RUN_DIR=str(root/'api'),HUMANLM_API_LEDGER=str(root/'stage_budget.json'),HUMANLM_GLOBAL_API_CAP='100',HUMANLM_GLOBAL_API_MAX_REQUESTS='10000',HUMANLM_API_RATE_STATE=str(root/'api/rate_state.json'),HUMANLM_EVALUATION_DEADLINE_UNIX=str(spec['deadline_unix']),HUMANLM_EVALUATION_RPM='60')
    tasks=[];all_gens={};all_samples={}
    for name in ('Q','H'):
        d=root/'v100'/name;m=read_json(d/'manifest.json');req=read_jsonl(d/'generation_requests.jsonl');gens=read_jsonl(d/'generations.jsonl');samples=read_json(d/'samples.json')
        if len(gens)!=len(req) or len({g['cache_key'] for g in gens})!=len(req):raise ValueError('Incomplete endpoint inference')
        all_gens[name]=gens;all_samples[name]=samples
        for task in ['response','stance','emotion','belief','value','goal','communication']:
            shard={**m,'requests_sha256':digest([q for q in req if q['task']==task]),'request_count':sum(q['task']==task for q in req)}
            tasks.append((name,task,shard,[q for q in req if q['task']==task],[g for g in gens if g['task']==task],samples,d/'scoring'/task))
    status(root,'scoring',nominal_jobs=sum(len(t[4])*(2 if t[1]=='response' else 1) for t in tasks),concurrent_workers=4);volume.commit()
    def score(t):
        name,task,m,req,gens,samples,out=t
        result=score_existing(m,req,gens,samples,judge,recipe=RECIPE,out=out,complete=complete,max_attempts=5)
        return name,task,result
    completed=0
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(score,t) for t in tasks]
            for future in as_completed(futures):
                name,task,res=future.result();completed+=1
                status(root,'scoring',completed_shards=completed,total_shards=len(tasks),last_model=name,last_task=task,accepted=res['accepted'],missing=res['missing']);volume.commit()
    finally:volume.commit()
    results={}
    for name in ('Q','H'):
        rows=[row for t in tasks if t[0]==name for row in read_jsonl(t[6]/'scores.jsonl')]
        write_json(root/'v100'/name/'combined_scores.json',rows);results[name]=rows
    if digest(all_samples['Q'])!=digest(all_samples['H']):raise ValueError('Q/H paired panel differs')
    analysis=endpoint_comparison(results['Q'],results['H'],all_samples['Q'])
    analysis['output_diagnostics']={name:output_diagnostics(all_gens[name],len(all_samples[name])) for name in ('Q','H')}
    ledger=Ledger(root/'stage_budget.json',limit=100,reserve=0,strict_limit=True).snapshot()
    analysis['budget']={'committed_including_compute_storage_reservations':sum(e.get('actual_usd') if e.get('actual_usd') is not None else e['reserved_usd'] for e in ledger['entries']),'api_actual_usd':sum(e['actual_usd'] for e in ledger['entries'] if e.get('kind')=='judge_direct' and e.get('actual_usd') is not None),'api_attempts':sum(e.get('kind')=='judge_direct' for e in ledger['entries'])}
    write_json(root/'v100/endpoint_summary.json',analysis)
    report=['# Public Q/H RQ1 endpoints — initial historical100','',f"Eligible paired panel: {len(all_samples['Q'])}. Differences are H minus Q.",'','|Metric|Q paired mean|H paired mean|H−Q|95% user-cluster CI|Paired n|','|---|---:|---:|---:|---|---:|']
    for metric,values in analysis['metrics'].items():
        fmt=lambda v:'missing' if v is None else f'{v:.5f}'
        report.append('|'+metric+'|'+fmt(values['Q_paired_mean'])+'|'+fmt(values['H_paired_mean'])+'|'+fmt(values['difference_left_minus_right'])+'|'+str(values['user_cluster_95_ci'])+'|'+str(values['paired_n'])+'|')
    report+=['','Intervals are exploratory and marginal. Two endpoints do not establish training dynamics or causality. Q is the pinned Qwen initialization, not an independently recovered author step0 checkpoint. Full raw evidence stays in Modal.','',json.dumps(analysis['budget'])]
    (root/'v100/REPORT.md').write_text('\n'.join(report)+'\n')
    status(root,'completed100',summary_path=str(root/'v100/endpoint_summary.json'),budget=analysis['budget']);volume.commit();return analysis
