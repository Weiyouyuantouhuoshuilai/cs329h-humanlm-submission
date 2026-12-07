"""Export-based native response generation and bounded scoring; no training changes."""
import ast,hashlib,json,os,re,subprocess,time,uuid,threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from humanlm_project.io import read_json,write_json,append_jsonl,digest
from humanlm_project.protocol import STATES,judge_prompt
from humanlm_project.scores import parse_scores

from humanlm_project.io import read_jsonl

_PARSERS={}
def native_response(raw,source):
    source=Path(source)
    if str(source) not in _PARSERS:
        tree=ast.parse(source.read_text())
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='parse_fields_strict_thinking')
        scope={'re':re,'Dict':dict,'List':list}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),scope)
        _PARSERS[str(source)]=scope['parse_fields_strict_thinking']
    fields=_PARSERS[str(source)](raw,['response'])
    strict=bool(fields.get('response','').strip())
    # Exact validation fallback from pinned HumanLMRewardManager, lines576-580.
    if not fields.get('response','').strip():
        fields['response']=raw.split('</think>')[-1].strip()
        clean=fields['response'].split('<response>')[-1].strip()
        if clean:fields['response']=clean
    return {'value':fields.get('response','').strip(),'strict_format_valid':strict,'validation_fallback_used':not strict}

def parse_evaluation_scores(raw,metric,states):
    from humanlm_project.official_judge import evaluation
    return evaluation(raw,metric,states)

def generate(cfg,manifest_path,volume,max_seconds):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    started=time.monotonic();manifest=read_json(manifest_path)
    out=Path(manifest_path).parent
    if manifest['parent_config_sha256']!=digest(cfg):raise RuntimeError('Evaluation/parent configuration mismatch')
    requests=read_jsonl(out/'generation_requests.jsonl')
    if len(requests)!=manifest['sample_count'] or digest(requests)!=manifest['requests_sha256']:raise RuntimeError('Evaluation requests changed')
    model=manifest['model']
    if model['kind']=='export':
        verification=read_json((Path(os.environ.get('HUMANLM_CACHE_ROOT','/cache'))/'runs')/cfg['run_id']/f"export_verification_step_{model['step']}.json")
        if verification.get('status')!='passed' or digest(verification)!=model['verification_sha256']:raise RuntimeError('Unverified or changed export')
        model_path=model['path']
    else:
        model_path=model['path']
        snapshot_download(model['repository'],revision=model['revision'],local_dir=model_path)
    existing={row['cache_key']:row for row in read_jsonl(out/'generations.jsonl')}
    todo=[r for r in requests if r['cache_key'] not in existing]
    if not todo:return {'cached':True,'records':len(existing),'seconds':time.monotonic()-started}
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True,trust_remote_code=False)
    encoded=tokenizer([r['prompt'] for r in todo],add_special_tokens=False)['input_ids']
    os.environ['HUMANLM_RUN_DIR']=str(out)
    if os.environ.get('HUMANLM_COMPUTE_BACKEND')!='runpod':os.environ['HUMANLM_MODAL_VOLUME']='cs329h-humanlm-training'
    monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw,power.limit','--format=csv,noheader,nounits','--loop=5'],stdout=(out/'gpu_samples.csv').open('a'),stderr=subprocess.DEVNULL)
    try:
        llm=LLM(model=model_path,tokenizer=model_path,dtype='bfloat16',trust_remote_code=False,tensor_parallel_size=1,max_model_len=6144,gpu_memory_utilization=.8,max_num_seqs=32,max_num_batched_tokens=8192,seed=manifest['decoding']['seed'],logits_processors=['humanlm_project.vllm_no_repeat:HumanLMNoRepeat'],enable_prefix_caching=True)
        d=manifest['decoding']
        params=SamplingParams(n=1,temperature=d['temperature'],top_p=d['top_p'],top_k=d['top_k'],max_tokens=d['max_new_tokens'],seed=d['seed'],stop=['</response>'],include_stop_str_in_output=False,extra_args={'humanlm_no_repeat_ngram_size':4})
        parser_source=Path('/workspace/verl/recipe/humanlm/reward_function.py')
        for start in range(0,len(todo),16):
            if time.monotonic()-started>max_seconds-120:break
            batch=todo[start:start+16];ids=encoded[start:start+16]
            acceptable=[i for i,prompt in enumerate(ids) if len(prompt)<=5120]
            outputs=llm.generate([{'prompt_token_ids':ids[i]} for i in acceptable],sampling_params=params,use_tqdm=False) if acceptable else []
            by_index=dict(zip(acceptable,outputs))
            for i,request in enumerate(batch):
                if i not in by_index:
                    record={**request,'status':'input_too_long','input_tokens':len(ids[i]),'technical_failure':True}
                else:
                    sample=by_index[i].outputs[0]
                    raw=tokenizer.decode(sample.token_ids,skip_special_tokens=True)
                    record={**request,'status':'generated','raw_generation':raw,'parsed':native_response(raw,parser_source),'input_tokens':len(ids[i]),'output_tokens':len(sample.token_ids),'finish_reason':sample.finish_reason,'stop_reason':sample.stop_reason,'generation_sha256':hashlib.sha256(raw.encode()).hexdigest(),'model_identity':manifest['model_identity'],'checkpoint_step':manifest.get('checkpoint_step')}
                append_jsonl(out/'generations.jsonl',record)
            volume.commit()
            print(json.dumps({'evaluation_target':manifest['target'],'new_records':min(start+16,len(todo)),'total_requested':len(requests)}),flush=True)
        result={'target':manifest['target'],'seconds':time.monotonic()-started,'records':len(read_jsonl(out/'generations.jsonl')),'requested':len(requests),'gpu_count':1,'no_api_calls_from_gpu':True}
        write_json(out/'generation_result.json',result);volume.commit();return result
    finally:
        monitor.terminate()
        try:monitor.wait(timeout=5)
        except subprocess.TimeoutExpired:monitor.kill();monitor.wait()
        volume.commit()

def prompt_for(manifest,sample,metric,candidate):
    if manifest['target']=='paper_test':
        from paper_native import scoring_prompt
        return scoring_prompt(sample,metric,candidate)
    return judge_prompt(sample,metric,candidate)

def reconcile_cached_scores(root,cfg,manifest,samples,backend):
    """Replay paid raw responses through upstream parsing; never select by score."""
    if backend!='anthropic':return {'reconciled':0}
    from humanlm_project.official_judge import evaluation
    root=Path(root);out=root/cfg['preflight_dir']/'evaluations'/manifest['target']
    judge=read_json(root/'configs/training_judges.json')['evaluation']
    generations={g['cache_key']:g for g in read_jsonl(out/'generations.jsonl') if g['cache_key'] in set(manifest['request_keys'])}
    by_id={s['sample_id']:s for s in samples};wanted={};ambiguous=set()
    for g in generations.values():
        if g.get('status')!='generated':continue
        for metric in ('response','response_states'):
            prompt=prompt_for(manifest,by_id[g['sample_id']],metric,g['parsed']['value']);ph=hashlib.sha256(prompt.encode()).hexdigest()
            key=digest({'generation_key':g['cache_key'],'generation_sha256':g['generation_sha256'],'metric':metric,'prompt':prompt,'judge':judge,'model_identity':manifest['model_identity'],'transport':'anthropic_direct'})
            base={'score_key':key,'sample_id':g['sample_id'],'generation_key':g['cache_key'],'generation_sha256':g['generation_sha256'],'model_identity':manifest['model_identity'],'checkpoint_step':manifest.get('checkpoint_step'),'metric':metric,'judge_sha256':digest(judge),'prompt_sha256':ph,'transport':'anthropic_direct'}
            if ph in wanted and wanted[ph]['score_key']!=key:ambiguous.add(ph)
            wanted[ph]=base
    existing={r['score_key']:r for r in read_jsonl(out/'scores.anthropic.jsonl')}
    ledger=read_json(out/'api_budget.json') if (out/'api_budget.json').exists() else {'entries':[]}
    order={r['key']:r['time'] for r in ledger['entries']}
    files=sorted((out/'judge_raw').glob('anthropic-*.json'),key=lambda p:(order.get(p.stem,float('inf')),p.name))
    accepted=set();changed=[]
    for path in files:
        d=read_json(path);response=d.get('response',{})
        if response.get('model')!='claude-haiku-4-5-20251001' or response.get('stop_reason')!='end_turn':continue
        ph=hashlib.sha256(d['prompt'].encode()).hexdigest();base=wanted.get(ph)
        if not base or ph in ambiguous or ph in accepted:continue
        raw=''.join(c.get('text','') for c in response['content'] if c['type']=='text')
        try:values=evaluation(raw,base['metric'],STATES)
        except (ValueError,KeyError,TypeError):continue
        accepted.add(ph);prior=existing.get(base['score_key'])
        if prior and prior.get('scores')==values:continue
        row={**base,'scores':values,'status':'ok','origin':'official_first_valid_cached_response','raw_output':raw,'recovered_from_raw':path.name}
        append_jsonl(out/'scores.anthropic.jsonl',row);changed.append({'score_key':base['score_key'],'raw_file':path.name,'prior_scores':prior.get('scores') if prior else None,'official_scores':values})
    result={'reconciled':len(changed),'changes':changed,'ambiguous_identical_prompts_not_reused':len(ambiguous),'additional_api_calls':0,'rule':'First officially valid cached response by durable request reservation order; never highest-score selection.'}
    write_json(out/'official_cache_reconciliation.json',result);return result

def score(root,cfg,manifest,samples,backend="openrouter"):
    """One local CPU writer per job, four API threads; every attempt is reserved."""
    if backend=="anthropic":
        from anthropic_transport import complete
    elif backend=="openrouter":
        from humanlm_project.training_reward import complete
    else:raise ValueError("Unknown Judge backend")
    root=Path(root);out=root/cfg['preflight_dir']/'evaluations'/manifest['target'];out.mkdir(parents=True,exist_ok=True)
    os.environ.update(HUMANLM_RUN_DIR=str(out),HUMANLM_API_CAP=str(manifest['api_cap_usd']),HUMANLM_API_MAX_REQUESTS=str(manifest['api_attempt_cap']),HUMANLM_API_RATE_STATE=str(root/cfg['preflight_dir']/'evaluation_api_rate_state.json'))
    judge=read_json(root/'configs/training_judges.json')['evaluation']
    if digest(judge)!=manifest['judge_sha256']:raise RuntimeError('Evaluation Judge changed from frozen protocol')
    reconcile_cached_scores(root,cfg,manifest,samples,backend)
    by_id={s['sample_id']:s for s in samples}
    expected=set(manifest['request_keys'])
    generations={g['cache_key']:g for g in read_jsonl(out/'generations.jsonl') if g['cache_key'] in expected}
    suffix='.anthropic' if backend=='anthropic' else ''
    score_file=out/f'scores{suffix}.jsonl';attempt_file=out/f'score_attempts{suffix}.jsonl';failure_file=out/f'score_failures{suffix}.jsonl'
    cached={s['score_key']:s for s in read_jsonl(score_file)}
    attempts=read_jsonl(attempt_file)
    failures=read_jsonl(failure_file)
    rejected_prompt_hashes=set()
    for path in (out/'judge_raw').glob('*.json'):
        data=read_json(path)
        if data.get('response',{}).get('error',{}).get('code')==429 and not data['response'].get('id') and not data['response'].get('usage'):
            rejected_prompt_hashes.add(hashlib.sha256(data['prompt'].encode()).hexdigest())
    legacy_rejections={(f['score_key'],f['attempt']) for f in failures if f['error_type']=='RuntimeError' and f.get('prompt_sha256') in rejected_prompt_hashes}
    rejected_ids={f['attempt_id'] for f in failures if f.get('http_status')==429 and f.get('attempt_id')}
    transport_profile=read_json(root/cfg['preflight_dir']/'evaluation_transport.json') if (root/cfg['preflight_dir']/'evaluation_transport.json').exists() else {}
    effective_cap=min(manifest['api_cap_usd'],transport_profile.get('completed_panel_cap_overrides_usd',{}).get(manifest['target'],manifest['api_cap_usd']))
    os.environ['HUMANLM_API_CAP']=str(effective_cap)
    rpm=int(transport_profile.get('request_gate_rpm',60))
    if not 1<=rpm<=600:raise ValueError('Invalid evaluation request rate')
    os.environ['HUMANLM_EVALUATION_RPM']=str(rpm)
    max_paid_attempts=int(transport_profile.get('max_paid_attempts',5))
    if max_paid_attempts!=5:raise RuntimeError('Official Judge retry limit must be5')
    abort=threading.Event()
    tasks=[]
    for g in generations.values():
        if g.get('technical_failure') or g.get('status')!='generated':continue
        sample=by_id[g['sample_id']];candidate=g['parsed']['value']
        for metric in ('response','response_states'):
            prompt=prompt_for(manifest,sample,metric,candidate)
            key=digest({'generation_key':g['cache_key'],'generation_sha256':g['generation_sha256'],'metric':metric,'prompt':prompt,'judge':judge,'model_identity':manifest['model_identity'],**({'transport':'anthropic_direct'} if backend=='anthropic' else {})})
            if key not in cached:tasks.append((key,g,sample,candidate,metric,prompt))
    def do(task):
        if abort.is_set():raise RuntimeError('Scoring aborted after an access/budget failure')
        key,g,sample,candidate,metric,prompt=task
        base={'score_key':key,'sample_id':g['sample_id'],'generation_key':g['cache_key'],'generation_sha256':g['generation_sha256'],'model_identity':manifest['model_identity'],'checkpoint_step':manifest.get('checkpoint_step'),'metric':metric,'judge_sha256':digest(judge),'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'transport':'anthropic_direct' if backend=='anthropic' else 'openrouter'}
        # Pinned official compute_reward skips judge for empty or exact-reference response.
        if not candidate or candidate.strip()==sample['completion'].strip():
            value=float(bool(candidate));scores={s:value for s in (STATES if metric=='response_states' else ['response'])}
            final={**base,'scores':scores,'status':'ok','origin':'official_empty_or_exact_match_fast_path'};append_jsonl(score_file,final);return final
        previous=[a for a in attempts if a['score_key']==key]
        charged=sum(a.get('attempt_id') not in rejected_ids and (a['score_key'],a['attempt']) not in legacy_rejections for a in previous)
        transport=len(previous)
        while charged<max_paid_attempts and transport<15:
            if abort.is_set():raise RuntimeError('Scoring aborted after access/budget failure')
            transport+=1;attempt_id=uuid.uuid4().hex
            append_jsonl(attempt_file,{**base,'attempt':transport,'model_attempt':charged+1,'attempt_id':attempt_id,'status':'started'})
            try:
                raw=complete(prompt,judge,metric)
                scores=parse_evaluation_scores(raw,metric,STATES)
                final={**base,'scores':scores,'status':'ok','origin':'official_judge','raw_output':raw}
                append_jsonl(score_file,final);return final
            except Exception as exc:
                limited=type(exc).__name__=='RateLimitRejected'
                append_jsonl(failure_file,{**base,'attempt':transport,'attempt_id':attempt_id,'error_type':type(exc).__name__,'http_status':429 if limited else getattr(exc,'status_code',None),'chargeable_model_attempt':not limited})
                if type(exc).__name__ in ('BudgetExceeded','GatewayAccessError'):
                    abort.set();raise
                if not limited:charged+=1
                if charged<max_paid_attempts and not limited:time.sleep(1)
        return {**base,'status':'missing'}
    concurrency=int(transport_profile.get("concurrency",4))
    if not 1<=concurrency<=32:raise ValueError("Invalid Judge transport concurrency")
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for i,result in enumerate(pool.map(do,tasks)):
            if i%100==0:print(json.dumps({'target':manifest['target'],'judge_jobs_completed':i+1,'jobs_to_score':len(tasks)}),flush=True)
    return summarize(root,cfg,manifest,samples,backend)

def summarize(root,cfg,manifest,samples,backend="openrouter"):
    import csv
    root=Path(root);out=root/cfg['preflight_dir']/'evaluations'/manifest['target']
    expected=set(manifest['request_keys'])
    gens={g['sample_id']:g for g in read_jsonl(out/'generations.jsonl') if g['cache_key'] in expected}
    scores={}
    suffix='.anthropic' if backend=='anthropic' else ''
    for row in read_jsonl(out/f'scores{suffix}.jsonl'):
        g=gens.get(row['sample_id'])
        if g and row['generation_key']==g['cache_key'] and row['generation_sha256']==g.get('generation_sha256') and row['model_identity']==manifest['model_identity'] and row.get('judge_sha256')==manifest['judge_sha256']:
            scores[(row['sample_id'],row['metric'])]=row
    rows=[]
    for sample in samples:
        sid=sample['sample_id'];g=gens.get(sid,{})
        row={'sample_id':sid,'user_id':sample['user_id'],'post_id':sample['post_id'],'target':manifest['target'],'checkpoint_step':manifest.get('checkpoint_step'),'generation_status':g.get('status','missing'),'output_tokens':g.get('output_tokens'),'strict_format_valid':g.get('parsed',{}).get('strict_format_valid')}
        overall=scores.get((sid,'response'),{}).get('scores',{});states=scores.get((sid,'response_states'),{}).get('scores',{})
        row['overall']=overall.get('response');row.update({s:states.get(s) for s in STATES});rows.append(row)
    names=['overall',*STATES]
    result={'target':manifest['target'],'checkpoint_step':manifest.get('checkpoint_step'),'model_identity':manifest['model_identity'],'sample_count':len(samples),'generated_count':len(gens),'metrics':{s:{'mean':sum(row[s] for row in rows if row[s] is not None)/sum(row[s] is not None for row in rows) if any(row[s] is not None for row in rows) else None,'count':sum(row[s] is not None for row in rows),'missing':sum(row[s] is None for row in rows)} for s in names},'complete':all(row[s] is not None for row in rows for s in names),'strict_format_valid_count':sum(bool(row['strict_format_valid']) for row in rows),'source':'fixed_panel_native_response_no_direct_state_generation'}
    result['judge_backend']=backend
    write_json(out/f'summary{suffix}.json',result)
    with (out/f'scores{suffix}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return result
