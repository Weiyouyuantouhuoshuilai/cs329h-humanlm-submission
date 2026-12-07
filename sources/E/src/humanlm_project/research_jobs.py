"""Pod jobs. Preparation is free; paid actions require an exact new stage authorization."""
import argparse,json,os,sys,time,hashlib
from pathlib import Path
from .io import read_json,write_json,read_jsonl,digest
from .research_execution import pod_only,authorize,authorize_evaluation,run_training

def pod_path(value):
    p=Path(value).resolve()
    if not p.is_relative_to('/workspace'):raise ValueError('Raw data/model/output paths must remain on Pod /workspace')
    return p

def setup(job):
    project=pod_only(job['project_root'])
    from .identity_mode import set_identity_fix
    set_identity_fix(job.get('identity_fix',True))
    if job.get('identity_manifest'):
        from .identity import configure_manifest
        configure_manifest(pod_path(job['identity_manifest']))
    return project

def prepare_eval(job,auth=None):
    project=setup(job)
    from .research_evaluation import requests_for,generation_manifest,request_protocol_identity
    if job['split']=='test':
        if auth is None:raise PermissionError('Frozen-test preparation authorization required before reading test data')
        authorize(auth,action='prepare-test/'+job['target'],identity=digest(job))
    samples=read_json(pod_path(job['samples_file']));model=job['model'];pod_path(model['path'])
    source_count=len(samples);eligibility=None
    if job.get('cache_file') and not job.get('eligibility_file'):raise ValueError('Conditioned eval requires a frozen common final-token panel')
    if job.get('eligibility_file'):
        eligibility=read_json(pod_path(job['eligibility_file']));keep=set(eligibility['sample_ids'])
        samples=[row for row in samples if row['sample_id'] in keep]
        if len(samples)!=len(keep):raise ValueError('Eligibility/sample IDs mismatch')
        if job.get('panel_size'):
            if job['panel_size'] not in (100,500):raise ValueError('Explicit nested evaluation panel size required')
            samples=samples[:job['panel_size']];keep={row['sample_id'] for row in samples}
        if len(samples)!=len(keep):raise ValueError('Eligibility/sample IDs mismatch')
    if job.get('cache_file'):
        from .conditioning_prompt import identity
        if job.get('conditioning_prompt')!=identity():raise ValueError('Bind the approved conditioning prompt before preparation')
    cache=read_json(pod_path(job['cache_file'])) if job.get('cache_file') else None
    proto,requests=requests_for(samples,model,split=job['split'],recipe=pod_path(job['recipe']),tasks=job['tasks'],cache_records=cache,expected_cache=job.get('expected_cache'))
    manifest=generation_manifest(target=job['target'],model=model,protocol=proto,requests=requests,sample_count=len(samples),deadline_unix=job['deadline_unix'] if job.get('deadline_unix') is not None else read_json(pod_path(job['public_h_reuse']['source_directory'])/'manifest.json')['deadline_unix'])
    from .judge_profile import profile_identity, frozen_judges
    manifest['judges_sha256']=profile_identity(project)
    manifest['judge_protocol']=frozen_judges(project)['protocol_id']
    manifest['panel_source_count']=source_count
    manifest['input_eligibility_sha256']=digest(eligibility) if eligibility is not None else None
    out=pod_path(job['output'])
    if out.exists():raise FileExistsError('Frozen evaluation bundle already exists')
    out.mkdir(parents=True)
    write_json(out/'samples.json',samples);write_json(out/'manifest.json',manifest)
    if eligibility is not None:write_json(out/'input_eligibility.json',eligibility)
    (out/'generation_requests.jsonl').write_text(''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in requests))
    bridged_generations=[]
    bridged_scores=[]
    if job.get('public_h_reuse'):
        from .research_reuse import verify_public_reuse
        reuse_source=job['public_h_reuse']
        bridged_generations,bridged_scores,receipt=verify_public_reuse(manifest,requests,samples,
            source_directory=pod_path(reuse_source['source_directory']),
            calibration_directory=pod_path(reuse_source['calibration_directory']) if reuse_source.get('calibration_directory') else None,
            recipe=pod_path(job['recipe']))
        if job.get('cache_only'):
            from .research_scoring import score_jobs
            from .judge_profile import frozen_judges
            expected=len(score_jobs(manifest,requests,bridged_generations,samples,frozen_judges(project)['evaluation']))
            if len(bridged_generations)!=len(requests) or len(bridged_scores)!=expected:raise ValueError('A reuse incomplete; stop instead of buying replacements')
        write_json(out/'public_h_reuse_receipt.json',receipt)
        (out/'imported_medium_scores.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in bridged_scores))
    if job.get('reuse_generation_files') or bridged_generations:
        from .research_evaluation import reusable_generations
        prior=bridged_generations+[row for path in job.get('reuse_generation_files',[]) for row in read_jsonl(pod_path(path))]
        reuse=reusable_generations(requests,prior)
        (out/'generations.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in reuse))
    else:reuse=[]
    return {'manifest_file':str(out/'manifest.json'),'manifest_sha256':digest(manifest),'requests':len(requests),'reused_generations':len(reuse),'judge_calls':0,
            'cache_protocol':{'prompt_sha256':request_protocol_identity(proto),
                              'decoding':manifest['decoding'],'parser':proto['native_parser_sha256']}}

def build_cache(job):
    setup(job)
    from .research_data import build_state_cache
    cache,coverage=build_state_cache(read_json(pod_path(job['samples_file'])),read_jsonl(pod_path(job['requests_file'])),read_jsonl(pod_path(job['generations_file'])),split=job['split'],predictor=job['predictor'],expected_protocol=job['expected_protocol'],manifest=read_json(pod_path(job['manifest_file'])))
    if job.get('require_complete') and coverage['missing_ids']:raise ValueError('Incomplete six-state cache; repair explicitly before downstream use')
    path=pod_path(job['output'])
    if path.exists():raise FileExistsError('Frozen cache already exists')
    write_json(path,cache);write_json(path.with_suffix('.coverage.json'),coverage)
    return {**coverage,'cache_file':str(path),'expected_cache':{'predictor':job['predictor'],**job['expected_protocol']}}

def prepare_training(job):
    setup(job)
    from . import training_data
    from .research_data import map_samples,write_training_bundle
    training_data.RECIPE=pod_path(job['recipe'])
    if job.get('conditioning') and not job.get('cache_file'):raise ValueError('Conditioned training needs frozen cache')
    kwargs={'cache_records':read_json(pod_path(job['cache_file'])),'expected_cache':job['expected_cache']} if job.get('conditioning') else {}
    samples=read_json(pod_path(job['samples_file']))
    if job.get('weekend_training_manifest'):
        from .research_data import verify_weekend_training_rows
        verify_weekend_training_rows(samples,read_json(pod_path(job['weekend_training_manifest'])))
    rows=map_samples(samples,split='train',**kwargs)
    eligibility=read_json(pod_path(job['eligibility_file'])) if job.get('eligibility_file') else None
    if job.get('conditioning') and eligibility is None:raise ValueError('C/N common final-token eligibility receipt required')
    source=read_json(pod_path(job['source_manifest_file'])) if job.get('source_manifest_file') else job['source_manifest']
    if job.get('source_manifest_file') and source.get('samples_sha256')!=digest(read_json(pod_path(job['samples_file']))):raise ValueError('Training pool source mismatch')
    manifest=write_training_bundle(rows,pod_path(job['output']),active_tasks=job['active_tasks'],source_manifest=source,eligibility=eligibility)
    if job.get('validation_samples_file'):
        from .research_data import map_samples
        import pyarrow as pa,pyarrow.parquet as pq
        vk={'cache_records':read_json(pod_path(job['validation_cache_file'])),'expected_cache':job.get('expected_validation_cache',job.get('expected_cache'))} if job.get('conditioning') else {}
        validation_samples=read_json(pod_path(job['validation_samples_file']))
        if job.get('validation_eligibility_file'):
            keep=set(read_json(pod_path(job['validation_eligibility_file']))['sample_ids'])
            validation_samples=[row for row in validation_samples if row['sample_id'] in keep]
        if job.get('validation_size'):
            validation_samples=validation_samples[:job['validation_size']]
            if len(validation_samples)!=job['validation_size']:raise ValueError('Insufficient common validation samples')
        val=map_samples(validation_samples,split='validation',**vk)
        if len(val) not in (40,50,100,500,1177):raise ValueError('Unexpected validation panel size')
        vp=pod_path(job['output'])/f'validation{len(val)}.parquet'
        pq.write_table(pa.Table.from_pylist(val),vp)
        with vp.open('rb') as stream:h=hashlib.file_digest(stream,'sha256').hexdigest()
        manifest['files'][vp.name]={'bytes':vp.stat().st_size,'sha256':h};manifest['status']='ready'
        write_json(pod_path(job['output'])/'manifest.json',manifest)
    return {k:v for k,v in manifest.items() if k not in ('ids',)}

def prepare_eligibility(job):
    setup(job)
    from . import training_data
    from .research_data import map_samples,matched_eligibility
    from transformers import AutoTokenizer
    training_data.RECIPE=pod_path(job['recipe'])
    samples=read_json(pod_path(job['samples_file']))
    cache=read_json(pod_path(job['cache_file']))
    c=map_samples(samples,split='train',cache_records=cache,expected_cache=job['expected_cache'])
    n=map_samples(samples,split='train')
    tokenizer=AutoTokenizer.from_pretrained(str(pod_path(job['model_path'])),local_files_only=True,trust_remote_code=False)
    result=matched_eligibility({'C':{'rows':c,'conditioned':True},'N':{'rows':n,'conditioned':False}},
        lambda prompt:len(tokenizer.encode(prompt,add_special_tokens=False)),recipe=pod_path(job['recipe']))
    out=pod_path(job['output'])
    if out.exists():raise FileExistsError('Frozen eligibility receipt exists')
    write_json(out,result)
    return {'eligible':result['eligible'],'total':result['total'],'receipt_sha256':digest(result)}

def prepare_eval_eligibility(job,auth=None):
    setup(job)
    from .research_evaluation import requests_for
    from .research_adapters import common_eligible
    from transformers import AutoTokenizer
    split=job.get('split','validation')
    if split=='test':
        if auth is None:raise PermissionError('Frozen test panel authorization required before reading samples')
        authorize(auth,action='prepare-test-eligibility/'+job['target'],identity=digest(job))
    samples=read_json(pod_path(job['samples_file']));cache=read_json(pod_path(job['cache_file']))
    model=job['model'];tokenizer=AutoTokenizer.from_pretrained(str(pod_path(model['path'])),local_files_only=True,trust_remote_code=False)
    _,a=requests_for(samples,model,split=split,recipe=pod_path(job['recipe']),tasks=['response'])
    _,b=requests_for(samples,model,split=split,recipe=pod_path(job['recipe']),tasks=['response'],cache_records=cache,expected_cache=job['expected_cache'])
    result=common_eligible({'native':{q['sample_id']:q['prompt'] for q in a},'conditioned':{q['sample_id']:q['prompt'] for q in b}},lambda text:len(tokenizer.encode(text,add_special_tokens=False)))
    if job.get('parent_eligibility_file'):
        parent=set(read_json(pod_path(job['parent_eligibility_file']))['sample_ids'])
        result['sample_ids']=[sid for sid in result['sample_ids'] if sid in parent]
        result['eligible']=len(result['sample_ids'])
        result['excluded_ids']=sorted({s['sample_id'] for s in samples}-set(result['sample_ids']))
    out=pod_path(job['output'])
    if out.exists():raise FileExistsError('Frozen common evaluation panel exists')
    write_json(out,result);return {'eligible':result['eligible'],'total':result['total'],'receipt_sha256':digest(result)}

def paid_action(command,job,auth):
    project=setup(job)
    if command=='probe-judges':
        from .research_api_probe import probe
        return probe(project,auth,pod_path(job['output']))
    if command=='dataset':
        from .research_assets import prepare_dataset
        return prepare_dataset(project,job['split'],pod_path(job['output']),auth,panel_size=job.get('panel_size',100))
    if command=='restore-data':
        from .research_assets import restore_evidence
        return restore_evidence(project,pod_path(job['output']),auth)
    if command=='export':
        from .research_export import export
        return export(read_json(pod_path(job['config_file'])),read_json(pod_path(job['bindings_file'])),auth,job['step'],pod_path(job['output']))
    if command=='model':
        from .research_assets import prepare_model
        return prepare_model(project,job['model'],pod_path(job['output']),auth)
    if command=='preflight':
        from .research_preflight import preflight
        return preflight(read_json(pod_path(job['config_file'])),read_json(pod_path(job['bindings_file'])),auth,model_receipt=read_json(pod_path(job['model_receipt'])),identity_manifest=pod_path(job['identity_manifest']),training_manifest=pod_path(job['training_manifest']),judge_probe_receipt=pod_path(job['judge_probe_receipt']) if job.get('judge_probe_receipt') else None,output=pod_path(job['output']),checks_during_training=job.get('checks_during_training',False))
    if command=='train':
        config=read_json(pod_path(job['config_file']));bindings=read_json(pod_path(job['bindings_file']))
        return run_training(config,bindings,auth,read_json(pod_path(job['asset_receipt'])),resume=job.get('resume'),resume_receipt=read_json(pod_path(job['resume_receipt'])) if job.get('resume') else None)
    directory=pod_path(job['directory']);manifest=read_json(directory/'manifest.json')
    if command in ('submit','collect') and job.get('allow_complete_cache') and not (directory/'modal_call.json').exists():
        authorize_evaluation(auth,manifest,read_only=command=='collect')
        from .research_evaluation import reusable_generations
        requests=read_jsonl(directory/'generation_requests.jsonl')
        rows=reusable_generations(requests,read_jsonl(directory/'generations.jsonl'))
        if len(rows)==manifest['request_count']:
            return {'state':'collected','origin':'complete_verified_cache','records':len(rows),'remote_calls':0}
    if command in ('submit','collect','cancel'):
        from .research_cloud import production_backend,submit,collect
        backend=production_backend(project,auth,manifest,read_only=command in ('collect','cancel'))
        if command=='submit':return submit(directory,auth,backend,model_receipt=read_json(pod_path(job['model_receipt'])))
        if command=='collect':return collect(directory,backend)
        receipt=read_json(directory/'modal_call.json')
        if receipt['manifest_sha256']!=digest(manifest):raise ValueError('Call identity mismatch')
        backend.cancel(receipt['call_id']);receipt['state']='cancelled';write_json(directory/'modal_call.json',receipt);return receipt
    if command=='score':
        from .judge_profile import profile_identity
        if manifest.get('judges_sha256')!=profile_identity(project):raise ValueError('Judge differs from prepared evaluation manifest')
        authorize_evaluation(auth,manifest,kind='score')
        from .research_execution import reserve_stage_fixed_costs
        reserve_stage_fixed_costs(auth)
        from .credentials import load_project_env
        load_project_env(project,required=('ANTHROPIC_API_KEY',) if read_json(project/'configs/training_judges.json')['evaluation'].get('transport')=='anthropic_direct' else ('OPENROUTER_API_KEY',))
        os.environ.update(HUMANLM_RUN_DIR=str(directory),HUMANLM_API_LEDGER=str(pod_path(auth['ledger_path'])),
            HUMANLM_GLOBAL_API_CAP=str(auth['total_cap_usd']),HUMANLM_GLOBAL_API_MAX_REQUESTS=str(auth['max_api_requests']),
            HUMANLM_API_RATE_STATE=str(pod_path(auth['rate_state_path'])),HUMANLM_EVALUATION_DEADLINE_UNIX=str(auth['deadline_unix']),
            HUMANLM_EVALUATION_RPM=str(auth['evaluation_rpm']),HUMANLM_OFFICIAL_UTILS=str(pod_path(job['recipe'])/'utils.py'))
        if str(project/'evaluation') not in sys.path:sys.path.insert(0,str(project/'evaluation'))
        from .training_reward import complete
        from .research_scoring import score_existing
        from .judge_profile import frozen_judges
        judge=frozen_judges(project)['evaluation']
        return score_existing(manifest,read_jsonl(directory/'generation_requests.jsonl'),read_jsonl(directory/'generations.jsonl'),read_json(directory/'samples.json'),judge,recipe=pod_path(job['recipe']),out=directory,complete=complete,max_attempts=5,reusable_scores=read_jsonl(directory/'imported_medium_scores.jsonl')+[row for path in job.get('reuse_score_files',[]) for row in read_jsonl(pod_path(path))])
    raise ValueError('Unknown action')

def verify_reused_scores(job):
    project=setup(job);directory=pod_path(job['directory'])
    manifest=read_json(directory/'manifest.json')
    from .judge_profile import frozen_judges,profile_identity
    if manifest.get('judges_sha256')!=profile_identity(project):raise ValueError('Judge identity differs')
    from .research_scoring import score_jobs,score_existing
    req=read_jsonl(directory/'generation_requests.jsonl');gens=read_jsonl(directory/'generations.jsonl');samples=read_json(directory/'samples.json')
    judge=frozen_judges(project)['evaluation'];rows=read_jsonl(directory/'imported_medium_scores.jsonl')
    index={row['score_key']:row for row in rows}
    for expected in score_jobs(manifest,req,gens,samples,judge):
        row=index.get(expected['score_key'])
        if not row or row.get('status')!='ok' or row.get('score_identity')!=expected['identity']:
            raise ValueError('Cached A scores incomplete; no paid fallback')
    def forbidden(*a,**kw):raise RuntimeError('Cache-only A cannot call a model')
    result=score_existing(manifest,req,gens,samples,judge,recipe=pod_path(job['recipe']),out=directory,
        complete=forbidden,reusable_scores=rows)
    result.update(new_model_calls=0,new_gpu_calls=0,source='verified_public_H_and_medium_cache')
    write_json(directory/'reuse_summary.json',result);return result


FREE_COMMANDS = ('rq3-partial','rq3-merge','rq3-panel','rq3-analyze','rq3-retain','verify-reused-scores','prepare-eval','build-cache','prepare-training','prepare-eligibility','prepare-eval-eligibility',
                 'select-pool','freeze-training','prepare-task-eligibility','verify-workflow-inputs','analyze-pairs')
PAID_COMMANDS = ('probe-judges','dataset','restore-data','export','model','preflight','train','submit','collect','cancel','score')


def dispatch(command, job, auth=None):
    """Single shared implementation for the CLI and receipt-based RQ2 runner."""
    if command in ('rq3-partial','rq3-merge','rq3-panel','rq3-analyze','rq3-retain'):
        from .rq3.jobs import dispatch_free
        return dispatch_free(command,job,auth)
    if command=='verify-reused-scores':return verify_reused_scores(job)
    if command in PAID_COMMANDS:
        if auth is None:raise PermissionError('Paid execution requires a new explicit authorization file')
        return paid_action(command,job,auth)
    if command in ('prepare-eval','prepare-eval-eligibility'):
        return {'prepare-eval':prepare_eval,'prepare-eval-eligibility':prepare_eval_eligibility}[command](job,auth)
    if command in ('build-cache','prepare-training','prepare-eligibility'):
        return {'build-cache':build_cache,'prepare-training':prepare_training,'prepare-eligibility':prepare_eligibility}[command](job)
    from . import research_handoffs as handoffs
    commands={'select-pool':handoffs.select_pool,'freeze-training':handoffs.freeze_training,
              'prepare-task-eligibility':handoffs.task_eligibility,'verify-workflow-inputs':handoffs.verify_inputs,
              'analyze-pairs':handoffs.analyze_pairs}
    if command not in commands:raise ValueError('Unknown job command')
    return commands[command](job)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=[*FREE_COMMANDS,*PAID_COMMANDS])
    p.add_argument('--job',required=True);p.add_argument('--authorization');p.add_argument('--execute',action='store_true')
    a=p.parse_args();job=read_json(a.job)
    if a.command in PAID_COMMANDS and not a.execute:
        print(json.dumps({'action':a.command,'execute':False,'job_sha256':digest(job),'required':'matching explicit stage authorization and RunPod host'}));return
    result=dispatch(a.command,job,read_json(a.authorization) if a.authorization else None)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
