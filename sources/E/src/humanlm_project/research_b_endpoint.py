"""B-only evaluation using existing remote H/state/A caches. No training or Pod lifecycle."""
import hashlib,json,math,os,re,time
from pathlib import Path
from .io import digest,read_json,read_jsonl,write_json
from .research import H
from .protocol import STATES
from .conditioning_prompt import identity as prompt_identity
from .judge_profile import profile_identity,frozen_judges

PANEL_SIZE=500
SOURCE=Path('/workspace/humanlm-cache/research/rq1-public-qh-20261130')
CALIBRATION=Path('/workspace/humanlm-cache/research/open-judge-thinking-20261201/gptoss120_medium')
ROOT=Path('/workspace/humanlm-cache/research/B500-statev1')

def validate_spec(spec,execution=True):
    if spec.get('scope')!='B500-two-stage-state-v1' or spec.get('conditioning_prompt')!=prompt_identity() or spec.get('judges_sha256')!=profile_identity():
        raise ValueError('B scope, prompt or Judge differs from approved scientific protocol')
    if spec.get('source')!=str(SOURCE) or spec.get('output')!=str(ROOT):raise ValueError('Frozen remote B assets differ')
    if spec.get('max_api_attempts')!=5000 or spec.get('fixed_compute_storage_reserved_usd')!=10:raise ValueError('Unexpected B resource bounds')
    if not isinstance(spec.get('cap_usd'),(float,int)) or not math.isfinite(spec['cap_usd']) or not 0<spec['cap_usd']<=20:raise ValueError('Bounded B budget required')
    project=Path(__file__).resolve().parents[2]
    for name,expected in spec.get('execution_source_sha256',{}).items():
        if hashlib.sha256((project/name).read_bytes()).hexdigest()!=expected:raise ValueError('B source changed after proposal freeze: '+name)
    if not spec.get('execution_source_sha256'):raise ValueError('B execution source binding missing')
    if execution and (spec.get('approved') is not True or not isinstance(spec.get('deadline_unix'),(int,float)) or not math.isfinite(spec['deadline_unix']) or time.time()>=spec['deadline_unix']):
        raise PermissionError('New approved B stage budget and deadline required')
    return True

def reserve(spec):
    from .budget import Ledger
    from .research_execution import reserve_once
    validate_spec(spec);ROOT.mkdir(parents=True,exist_ok=True)
    ledger=Ledger(ROOT/'budget.json',limit=spec['cap_usd'],reserve=0,strict_limit=True)
    reserve_once(ledger,'B-fixed-compute-storage',10,'CPU_GPU_storage_upper')
    return ledger

def verify_model(model,receipt):
    if receipt.get('status')!='passed' or any(receipt.get(k)!=H[k] for k in H) or receipt.get('path')!=model['path']:
        raise ValueError('Pinned H weight receipt differs')
    inventory=receipt.get('files',{})
    if not any(n.endswith('.safetensors') for n in inventory) or 'tokenizer.json' not in inventory:raise ValueError('Incomplete pinned H inventory')
    for name,entry in inventory.items():
        path=Path(model['path'])/name
        if path.is_symlink() or not path.resolve().is_relative_to(Path(model['path']).resolve()) or not path.is_file() or path.stat().st_size!=entry['bytes']:raise ValueError('Cached H file differs')
        if entry['algorithm']=='sha256':
            with path.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
        elif entry['algorithm']=='git_blob_sha1':
            h=hashlib.sha1();h.update(('blob '+str(path.stat().st_size)+'\0').encode())
            with path.open('rb') as stream:
                for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
            actual=h.hexdigest()
        else:raise ValueError('Unknown model receipt hash algorithm')
        if actual!=entry['hash']:raise ValueError('Cached H hash differs')

def prepare(spec,recipe,token_count=None):
    validate_spec(spec);reserve(spec)
    prior=ROOT/'preparation.json'
    if prior.exists():
        receipt=read_json(prior)
        if receipt['spec_sha256']!=digest(spec):raise ValueError('B stage changed on resume')
        return receipt
    from .identity import configure_manifest
    from .research_evaluation import requests_for,generation_manifest,request_protocol_identity
    from .research_reuse import verify_public_reuse
    from .research_data import build_state_cache
    configure_manifest(SOURCE/'restored/data/identity/manifest.json')
    source=SOURCE/'v500/H';old=read_json(source/'manifest.json');samples=read_json(source/'samples.json');model=old['model']
    if len(samples)!=PANEL_SIZE or digest(samples)!=old['protocol']['panel_sha256'] or any(model.get(k)!=v for k,v in H.items()):raise ValueError('Wrong H/validation500 source')
    verify_model(model,read_json(SOURCE/'H.model_verified.json'))
    proto,state_requests=requests_for(samples,model,split='validation',recipe=recipe,tasks=list(STATES))
    state_manifest=generation_manifest(target='Hstates',model=model,protocol=proto,requests=state_requests,sample_count=PANEL_SIZE,deadline_unix=spec['deadline_unix'])
    state_generations,_,reuse=verify_public_reuse(state_manifest,state_requests,samples,source_directory=source,recipe=recipe)
    cache_protocol={'prompt_sha256':request_protocol_identity(proto),'decoding':state_manifest['decoding'],'parser':proto['native_parser_sha256']}
    predictor={k:model[k] for k in H}
    cache,coverage=build_state_cache(samples,state_requests,state_generations,split='validation',predictor=predictor,expected_protocol=cache_protocol,manifest=state_manifest)
    if coverage['complete']!=PANEL_SIZE:raise ValueError('Incomplete old six-state predictions; do not silently regenerate')
    expected_cache={'predictor':predictor,**cache_protocol}
    _,a_requests=requests_for(samples,model,split='validation',recipe=recipe,tasks=['response'])
    _,b_requests=requests_for(samples,model,split='validation',recipe=recipe,tasks=['response'],cache_records=cache,expected_cache=expected_cache)
    if token_count is None:
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(model['path'],local_files_only=True,trust_remote_code=False)
        token_count=lambda value:len(tok.encode(value,add_special_tokens=False))
    lengths={name:{q['sample_id']:token_count(q['prompt']) for q in rows} for name,rows in [('A',a_requests),('B',b_requests)]}
    eligible=[s for s in samples if lengths['A'][s['sample_id']]<=5120 and lengths['B'][s['sample_id']]<=5120]
    if not eligible:raise ValueError('No jointly eligible A/B samples')
    # Rebuild only panel metadata; per-sample request fingerprints remain stable.
    manifests={};jobs={}
    for label in ['A','B']:
        kw={'cache_records':cache,'expected_cache':expected_cache} if label=='B' else {}
        protocol,req=requests_for(eligible,model,split='validation',recipe=recipe,tasks=['response'],**kw)
        m=generation_manifest(target=label,model=model,protocol=protocol,requests=req,sample_count=len(eligible),deadline_unix=spec['deadline_unix'])
        m.update(judges_sha256=profile_identity(),conditioning_prompt=prompt_identity() if label=='B' else None)
        directory=ROOT/label;directory.mkdir(parents=True,exist_ok=True)
        write_json(directory/'manifest.json',m);write_json(directory/'samples.json',eligible)
        (directory/'generation_requests.jsonl').write_text(''.join(json.dumps(q)+'\n' for q in req))
        if label=='A':
            gens,scores,receipt=verify_public_reuse(m,req,eligible,source_directory=source,calibration_directory=CALIBRATION,recipe=recipe)
            if len(gens)!=len(eligible) or len(scores)!=2*len(eligible):raise ValueError('A scoring cache incomplete; no paid fallback')
            (directory/'generations.jsonl').write_text(''.join(json.dumps(g)+'\n' for g in gens))
            (directory/'imported_scores.jsonl').write_text(''.join(json.dumps(g)+'\n' for g in scores))
        manifests[label]=str(directory/'manifest.json');jobs[label]={'manifest_sha256':digest(m)}
    write_json(ROOT/'state_cache.json',cache)
    write_json(ROOT/'common_panel.json',{'source_n':PANEL_SIZE,'eligible_n':len(eligible),'sample_ids':[s['sample_id'] for s in eligible],
        'excluded_ids':[s['sample_id'] for s in samples if s not in eligible],'lengths':lengths})
    result={'spec_sha256':digest(spec),'manifests':manifests,'identities':jobs,'eligible_n':len(eligible),
        'source_n':PANEL_SIZE,'first_stage_reused':len(state_generations),'new_first_stage_generations':0,'A_new_calls':0,
        'new_B_response_generations':len(eligible),'nominal_B_Judge_calls':2*len(eligible),'training_steps':0}
    write_json(prior,result);return result

def score(spec,recipe):
    validate_spec(spec);ledger=reserve(spec)
    prepared=read_json(ROOT/'preparation.json')
    if prepared['spec_sha256']!=digest(spec):raise ValueError('Prepared B stage changed')
    os.environ.update(HUMANLM_RUN_DIR=str(ROOT/'B'),HUMANLM_API_LEDGER=str(ROOT/'budget.json'),
        HUMANLM_GLOBAL_API_CAP=str(spec['cap_usd']),HUMANLM_GLOBAL_API_MAX_REQUESTS=str(spec['max_api_attempts']+1),
        HUMANLM_API_RATE_STATE=str(ROOT/'rate_state.json'),HUMANLM_EVALUATION_DEADLINE_UNIX=str(spec['deadline_unix']),
        HUMANLM_EVALUATION_RPM='240')
    from .identity import configure_manifest
    configure_manifest(SOURCE/'restored/data/identity/manifest.json')
    from .research_scoring import score_existing
    from .training_reward import complete
    summaries={};rows={}
    for label in ['A','B']:
        directory=ROOT/label;m=read_json(directory/'manifest.json')
        if digest(m)!=prepared['identities'][label]['manifest_sha256']:raise ValueError('B manifest changed after preparation')
        def forbidden(*a,**kw):raise RuntimeError('A cache reuse cannot call a model')
        if label=='A':
            summaries[label]=score_existing(m,read_jsonl(directory/'generation_requests.jsonl'),read_jsonl(directory/'generations.jsonl'),read_json(directory/'samples.json'),frozen_judges()['evaluation'],recipe=recipe,out=directory,complete=forbidden,max_attempts=5,reusable_scores=read_jsonl(directory/'imported_scores.jsonl'))
        else:
            from .research_parallel_scoring import score_parallel
            summaries[label]=score_parallel(m,read_jsonl(directory/'generation_requests.jsonl'),read_jsonl(directory/'generations.jsonl'),read_json(directory/'samples.json'),frozen_judges()['evaluation'],recipe=recipe,out=directory,complete=complete,workers=8)
        rows[label]=read_jsonl(directory/'scores.jsonl')
    from .research_analysis import paired_response_difference
    samples=read_json(ROOT/'B/samples.json');R=paired_response_difference(rows['B'],rows['A'],samples)
    posts=[{**s,'user_id':s['post_id']} for s in samples]
    R['post_cluster_95_ci']=paired_response_difference(rows['B'],rows['A'],posts)['user_cluster_95_ci']
    dims={}
    for state in STATES:
        projected={label:[{**row,'metric':'response','scores':{'response':row['scores'][state]}} for row in values if row['metric']=='response_states' and row['status']=='ok'] for label,values in rows.items()}
        dims[state]=paired_response_difference(projected['B'],projected['A'],samples)
    panel=read_json(ROOT/'common_panel.json');account=ledger.snapshot();entries=account['entries']
    budget={'cap_usd':spec['cap_usd'],'committed_including_reservations':sum(e['actual_usd'] if e.get('actual_usd') is not None else e['reserved_usd'] for e in entries),'settled_with_fee_buffer':sum(e['actual_usd'] for e in entries if e.get('actual_usd') is not None),'unknown_reserved':sum(e['reserved_usd'] for e in entries if e.get('actual_usd') is None)}
    reflected={label:[{**row,'metric':'response','scores':{'response':sum(row['scores'][state] for state in STATES)/len(STATES)}} for row in values if row['metric']=='response_states' and row['status']=='ok' and all(state in row['scores'] for state in STATES)] for label,values in rows.items()}
    Smean=paired_response_difference(reflected['B'],reflected['A'],samples)
    Smean['post_cluster_95_ci']=paired_response_difference(reflected['B'],reflected['A'],posts)['user_cluster_95_ci']
    result={'status':'completed','panel':{'source_n':panel['source_n'],'eligible_n':panel['eligible_n'],'excluded_n':len(panel['excluded_ids']),'sample_ids_sha256':digest(panel['sample_ids'])},
        'summaries':summaries,'B_minus_A_R':R,'B_minus_A_S_mean':Smean,'six_S_changes':dims,'D_note':'No new D: same frozen H predictor and cached outputs.',
        'first_stage_reused':prepared['first_stage_reused'],'new_first_stage_generations':0,'A_new_calls':0,'training_steps':0,
        'budget':budget,'conditioning_prompt':prompt_identity(),'judges_sha256':profile_identity()}
    write_json(ROOT/'result.json',result);return result
