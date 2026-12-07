"""Replay recorded requests through pinned upstream metric functions. No real LLM calls."""
import ast,asyncio,builtins,collections,copy,datetime,hashlib,io,json,os,re,sys,types
from pathlib import Path
from .io import read_json,read_jsonl,write_json,append_jsonl,digest
from .protocol import STATES

class ReplayProvider:
    def __init__(self):self.current=[];self.index=0;self.calls=0;self.prompt_mismatches=[];self.models=collections.Counter()
    async def complete(self,**kwargs):
        if not self.current:raise RuntimeError('No recorded response: real LLM access is disabled')
        index=min(self.index,len(self.current)-1);entry=self.current[index];self.index+=1;self.calls+=1
        actual=entry['prompt'];expected=kwargs['messages'][0]['content']
        if actual!=expected:self.prompt_mismatches.append({'actual_sha256':hashlib.sha256(actual.encode()).hexdigest(),'native_sha256':hashlib.sha256(expected.encode()).hexdigest()})
        data=entry['response'];self.models[data.get('model','missing')]+=1
        raw=''.join(block.get('text','') for block in data.get('content',[]) if block.get('type')=='text')
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=raw))],usage=data.get('usage',{}))

async def no_sleep(seconds):pass

def native_functions(recipe):
    """Compile the original async metric bodies unchanged, with API/logging stubs."""
    utils=ast.parse((recipe/'utils.py').read_text())
    nodes=[n for n in utils.body if isinstance(n,ast.FunctionDef) and n.name in ('extract_json','parse_messages','strip_system_prompt')]
    ns={'re':re,'json':json};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(recipe/'utils.py'),'exec'),ns)
    def safe_open(path,*args,**kwargs):
        if str(path).startswith('/dfs/project/kgrlm/common/llm_twin/log_state_reward'):return io.StringIO()
        return builtins.open(path,*args,**kwargs)
    result={}
    for filename,name in [('state_reward.py','compute_batch_score'),('state_reward_on_response.py','compute_score')]:
        tree=ast.parse((recipe/'metrics'/filename).read_text())
        selected=[n for n in tree.body if (isinstance(n,ast.Assign) and any(getattr(t,'id',None)=='STATE_PROMPT_BATCHED' for t in n.targets)) or (isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in ('extract_usage',name))]
        namespace={**ns,'os':os,'asyncio':types.SimpleNamespace(sleep=no_sleep),'open':safe_open,'print':lambda *a,**k:None}
        exec(compile(ast.Module(body=selected,type_ignores=[]),str(recipe/'metrics'/filename),'exec'),namespace)
        result[name]=namespace[name]
    strict_node=next(n for n in ast.parse((recipe/'reward_function.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='parse_fields_strict_thinking')
    parser_ns={'re':re,'Dict':dict,'List':list};exec(compile(ast.Module(body=[strict_node],type_ignores=[]),str(recipe/'reward_function.py'),'exec'),parser_ns)
    result['parse']=parser_ns['parse_fields_strict_thinking'];return result

def native_mapper(recipe):
    tree=ast.parse((recipe/'process_dataset.py').read_text())
    selected=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in ('format_persona','is_valid_persona_json','DatasetMapper','RedditMapper')]
    ns={'json':json,'datetime':datetime,'hashlib':hashlib};exec(compile(ast.Module(body=selected,type_ignores=[]),str(recipe/'process_dataset.py'),'exec'),ns)
    mapper=ns['RedditMapper']('Reddit',False,(recipe/'system_prompts/sebvgcr_response.txt').read_text().strip(),'reddit','response',None)
    mapper.field_dropout_prob=mapper.item_dropout_prob=0.;ns['mapper']=mapper
    return mapper.make_map_fn('val')

def normalized(sample):
    sample=copy.deepcopy(sample)
    for key in ('persona','prompt','metadata'):
        if isinstance(sample.get(key),str):sample[key]=json.loads(sample[key])
    for message in sample['prompt']:
        if isinstance(message['metadata'],str):message['metadata']=json.loads(message['metadata'])
    return sample

def native_value(raw,task,parse):
    fields=parse(raw,[task]);value=fields.get(task,'').strip()
    if not value:
        value=raw.split('</think>')[-1].strip();clean=value.split('<'+task+'>')[-1].strip()
        if clean:value=clean
    return value

async def audit_jobs(root,recipe,volume,panel_size=100):
    if panel_size not in (100,500):raise ValueError('Only frozen100 or500 panels')
    panel='v'+str(panel_size)
    from .identity import configure_manifest,canonicalize_target_authors
    from .research_scoring import score_jobs
    configure_manifest(root/'restored/data/identity/manifest.json')
    functions=native_functions(recipe);map_fn=native_mapper(recipe)
    original=read_json(root/'restored/data/validation_panel_500.json')[:panel_size]
    attempts=collections.defaultdict(list)
    for row in read_jsonl(root/'api/judge_attempts.jsonl'):
        if '|' not in row['task']:continue
        _,key=row['task'].split('|',1);attempts[key].append(row['attempt_id'])
    provider=ReplayProvider();fake=types.ModuleType('litellm');fake.acompletion=provider.complete
    blocked=types.ModuleType('openai')
    def forbidden(*a,**k):raise RuntimeError('Real OpenAI/LLM access forbidden during native replay')
    blocked.AsyncOpenAI=forbidden
    previous={k:sys.modules.get(k) for k in ('litellm','openai')};sys.modules['litellm']=fake;sys.modules['openai']=blocked
    counts=collections.Counter();mismatch=[];rejects=[];per_metric=collections.Counter()
    try:
        for model in ('Q','H'):
            directory=root/panel/model;m=read_json(directory/'manifest.json');samples=read_json(directory/'samples.json');req=read_jsonl(directory/'generation_requests.jsonl');gens=read_jsonl(directory/'generations.jsonl');scores=read_json(directory/'combined_scores.json')
            accepted={row['score_key']:row for row in scores};judge=scores[0]['score_identity']['judge']
            if len(samples)!=len(original):raise ValueError('Original/current panel size mismatch')
            mapped={}
            for index,(sample,raw) in enumerate(zip(samples,original)):
                if any(sample[key]!=raw[key] for key in ('user_id','persona','prompt','completion')):raise ValueError('Stored samples differ from original frozen panel')
                fixed=canonicalize_target_authors(normalized(raw),split='evaluation');mapped[sample['sample_id']]=map_fn(fixed,index)
                counts['original_input_rows_verified']+=1
            for g in gens:
                value=native_value(g['raw_generation'],g['task'],functions['parse'])
                counts['generation_parses_checked']+=1
                if value!=g['parsed']['value']:mismatch.append({'kind':'generation_parse','model':model,'sample_id':g['sample_id'],'task':g['task']})
            config=read_json(recipe/'state_config/sebvgcr.json');rconfig=read_json(recipe/'state_config/r.json')
            jobs=score_jobs(m,req,gens,samples,judge)
            for job in jobs:
                key=job['score_key'];metric=job['metric'];g=job['generation'];sample=job['sample'];recorded=[]
                for aid in attempts.get(key,[]):
                    p=root/'api/judge_raw'/(aid+'.json')
                    if p.exists():recorded.append(read_json(p))
                if not recorded:
                    counts['fast_paths_or_missing_recorded_calls']+=1;continue
                provider.current=recorded;provider.index=0;provider.prompt_mismatches=[]
                candidate=native_value(g['raw_generation'],g['task'],functions['parse'])
                row=mapped[sample['sample_id']];extra=dict(row['extra_info']);reference=row['reward_model']['ground_truth']
                try:
                    if metric=='response_states':
                        output=await functions['compute_score']('reddit',candidate,reference,extra,str(recipe/'state_config/sebvgc.json'),model=judge['model'],temperature=judge['temperature'],max_tokens=judge['max_tokens'])
                        native_scores={name:output[name] for name in STATES}
                    else:
                        task=g['task'];extra.update(state_name=task,state_desc=(rconfig if task=='response' else config)[task]['desc'])
                        output=await functions['compute_batch_score']('reddit',[candidate],reference,extra,model=judge['model'],temperature=judge['temperature'],max_tokens=judge['max_tokens'])
                        native_scores={task:output[0]['score']}
                except Exception as exc:
                    native_scores=None;rejects.append({'model':model,'metric':metric,'score_key':key,'native_error_type':type(exc).__name__,'native_error':str(exc)[:200],'recorded_attempts':len(recorded)})
                per_metric[metric]+=1;counts['logical_jobs_replayed']+=1;counts['recorded_paid_attempts_checked']+=len(recorded)
                counts['native_prompt_comparisons']+=provider.index
                if provider.prompt_mismatches:
                    mismatch.append({'kind':'actual_prompt_differs_from_original_native_function','model':model,'metric':metric,'score_key':key,'hashes':provider.prompt_mismatches})
                ours=accepted.get(key)
                if native_scores is None:
                    if ours is not None:mismatch.append({'kind':'native_rejects_ours_accepted','model':model,'metric':metric,'score_key':key})
                    else:counts['matching_rejections']+=1
                elif ours is None:mismatch.append({'kind':'native_accepts_ours_missing','model':model,'metric':metric,'score_key':key,'native_scores':native_scores})
                elif set(native_scores)!=set(ours['scores']) or any(abs(native_scores[k]-ours['scores'][k])>1e-12 for k in native_scores):mismatch.append({'kind':'accepted_score_difference','model':model,'metric':metric,'score_key':key,'native':native_scores,'ours':ours['scores']})
                else:counts['matching_accepted_scores']+=1
                if provider.index!=len(recorded):mismatch.append({'kind':'native_retry_count_differs','model':model,'metric':metric,'recorded':len(recorded),'native':provider.index})
                if counts['logical_jobs_replayed']%100==0:
                    progress={'counts':dict(counts),'mismatches':len(mismatch),'last_model':model,'last_metric':metric}
                    write_json(root/('rubric_audit_progress.json' if panel_size==100 else 'v500/rubric_audit_progress.json'),progress);volume.commit();print(json.dumps(progress),flush=True)
    finally:
        for key,value in previous.items():
            if value is None:sys.modules.pop(key,None)
            else:sys.modules[key]=value
    result={'status':'passed' if not mismatch else 'mismatch_found','counts':dict(counts),'per_metric':dict(per_metric),'native_judge_response_models':dict(provider.models),'mismatches':mismatch,'native_rejections':rejects,'new_llm_calls':0,'new_gpu_calls':0,'oracle':'Unchanged original metric async bodies + original mapper and utils; provider replaced by recorded-response stub only, native error-file logging redirected to RAM','source_hashes':{name:hashlib.sha256((recipe/name).read_bytes()).hexdigest() for name in ('metrics/state_reward.py','metrics/state_reward_on_response.py','utils.py','process_dataset.py','reward_function.py')}}
    result['panel_size']=panel_size
    write_json(root/('JUDGE_RUBRIC_NATIVE_REPLAY_AUDIT.json' if panel_size==100 else 'v500/JUDGE_RUBRIC_NATIVE_REPLAY_AUDIT.json'),result);volume.commit();return result

def run(spec,volume,panel_size=100):
    from .research_endpoint import scope
    volume.reload();root=scope(spec)
    if panel_size==500 and read_json(root/'extension500_status.json')['phase']!='completed500':raise RuntimeError('Complete500 scoring before native replay')
    result=asyncio.run(audit_jobs(root,Path('/workspace/recipe'),volume,panel_size))
    if panel_size==500 and result['status']=='passed':
        from .research_endpoint_analysis import score_vectors
        from .research_analysis import paired_response_difference
        samples=read_json(root/'v500/Q/samples.json')
        vectors={name:score_vectors(read_json(root/'v500'/name/'combined_scores.json'),samples) for name in ('Q','H')}
        level=1-.05/12;inference={'family':'six S plus six D comparisons','family_alpha':.05,'method':'Bonferroni-adjusted user-cluster percentile bootstrap intervals','per_metric_confidence':level,'draws':20000,'dimensions':{}}
        for prefix in ('S','D'):
            for state in STATES:
                name=prefix+'_'+state
                def rows(model):return [{'sample_id':sid,'metric':'response','status':'ok','scores':{'response':v[name]}} for sid,v in vectors[model].items() if name in v]
                value=paired_response_difference(rows('H'),rows('Q'),samples,draws=20000,extra_confidence_levels=(level,))
                posts=[{**s,'user_id':s['post_id']} for s in samples]
                post=paired_response_difference(rows('H'),rows('Q'),posts,draws=20000,extra_confidence_levels=(level,))
                value['post_cluster_family12_ci']=post['extra_cluster_percentile_intervals'][str(level)]
                value['post_clusters']=post['users']
                inference['dimensions'][name]=value
        result['family12_inference']=inference
        first=read_json(root/'v100/endpoint_summary.json');full=read_json(root/'v500/endpoint_summary.json')
        if full['first100_reused']['generations_each']!=700:raise ValueError('Exact-prefix reuse certificate missing')
        remainder={'scope':'Remaining historical400, exact weighted subtraction of identical-score paired prefix; point estimates only; shared users/posts mean this is not an independent replication','metrics':{}}
        for name,new in full['metrics'].items():
            old=first['metrics'][name];n=new['paired_n']-old['paired_n']
            if n<=0:raise ValueError('No additional paired data')
            q=(new['Q_paired_mean']*new['paired_n']-old['Q_paired_mean']*old['paired_n'])/n
            h=(new['H_paired_mean']*new['paired_n']-old['H_paired_mean']*old['paired_n'])/n
            remainder['metrics'][name]={'paired_n':n,'Q_mean':q,'H_mean':h,'H_minus_Q':h-q}
        result['remaining400']=remainder
        write_json(root/'v500/JUDGE_RUBRIC_NATIVE_REPLAY_AUDIT.json',result);volume.commit()
    return result
