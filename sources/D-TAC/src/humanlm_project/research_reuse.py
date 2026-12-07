"""Verify/rebind existing public-H outputs and medium scores; zero model calls."""
import hashlib
from pathlib import Path
from .io import digest,read_json,read_jsonl,write_json
from .research_evaluation import input_identity,request_protocol_identity
from .research_scoring import score_jobs,scoring_prompt,parse_result
from .training_reward import payload
from .judge_profile import frozen_judges,reasoning_evidence
from .protocol import STATES

def normalized_payload(body):
    value=dict(body)
    if value.get('stream') is False:value.pop('stream')
    if value.get('transforms')==[]:value.pop('transforms')
    return value

def verify_public_reuse(manifest,requests,samples,*,source_directory,calibration_directory=None,recipe):
    source=Path(source_directory);old=read_json(source/'manifest.json')
    if old['model'].get('repository')!='snap-stanford/humanlm-opinion' or any(
        old['model'].get(k)!=manifest['model'].get(k) for k in ('repository','revision')):
        raise ValueError('Public H model repository/revision mismatch')
    if request_protocol_identity(old['protocol'])!=request_protocol_identity(manifest['protocol']):
        raise ValueError('Policy prompt/decode/parser/conditioning protocol mismatch')
    original={x['sample_id']:x for x in read_json(source/'samples.json')}
    for sample in samples:
        if sample['sample_id'] not in original or digest(sample)!=digest(original[sample['sample_id']]):
            raise ValueError('Sample/context/reference differs from recorded H panel')
    oldreq={(q['sample_id'],q['task']):q for q in read_jsonl(source/'generation_requests.jsonl')}
    oldgen={g['cache_key']:g for g in read_jsonl(source/'generations.jsonl')}
    generations=[];source_keys={}
    for q in requests:
        oq=oldreq.get((q['sample_id'],q['task']))
        if not oq or any(q.get(k)!=oq.get(k) for k in ('prompt','input_sha256','row_hash','bundle_sha256')):
            raise ValueError('Existing H generation request differs')
        g=oldgen.get(oq['cache_key'])
        if not g or g.get('status')!='generated' or any(g.get(k)!=v for k,v in oq.items()):
            raise ValueError('Existing H generation missing or identity mismatch')
        if hashlib.sha256(g['raw_generation'].encode()).hexdigest()!=g['generation_sha256']:
            raise ValueError('Existing generation raw hash mismatch')
        generations.append({**g,**q,'reuse_provenance':{'source_manifest_sha256':digest(old),
            'source_cache_key':g['cache_key'],'same_pinned_model_different_path_allowed':True}})
        source_keys[q['cache_key']]=g['cache_key']
    if calibration_directory is None:return generations,[],{'generation_count':len(generations),'score_count':0,'new_calls':0}
    calibration=Path(calibration_directory);judge=frozen_judges()['evaluation']
    haiku_rows=read_json(source/'combined_scores.json')
    old_judge=haiku_rows[0]['score_identity']['judge']
    oldjobs=score_jobs(old,read_jsonl(source/'generation_requests.jsonl'),list(oldgen.values()),list(original.values()),old_judge)
    oldjob={(j['generation']['cache_key'],j['metric']):j for j in oldjobs}
    recorded={x['source_score_key']:x for x in read_jsonl(calibration/'scores.jsonl') if x.get('policy')=='H'}
    accepted=[]
    for job in score_jobs(manifest,requests,generations,samples,judge):
        metric=job['metric'];prior=oldjob[(source_keys[job['generation']['cache_key']],metric)]
        row=recorded.get(prior['score_key'])
        if row is None:continue
        if row.get('status')!='ok' or row.get('sample_id')!=job['sample']['sample_id'] or row.get('metric')!=metric:
            raise ValueError('Calibration score mapping mismatch')
        rawpath=calibration/'raw'/(row['attempt_id']+'.json');raw=read_json(rawpath)
        job['split']=manifest['protocol']['split'];prompt=scoring_prompt(job,recipe=recipe)
        expected=normalized_payload(payload(prompt,judge))
        if normalized_payload(raw['request'])!=expected or row['prompt_sha256']!=hashlib.sha256(prompt.encode()).hexdigest():
            raise ValueError('Recorded medium Judge request differs from frozen profile/rubric')
        data=raw['response']
        if raw.get('http_status')!=200 or data.get('provider')!='Crusoe' or data.get('model')!=judge['model'] or not reasoning_evidence(data)['verified'] or data['choices'][0].get('finish_reason')!='stop':
            raise ValueError('Recorded Judge provider/model/reasoning/final output mismatch')
        values=parse_result(data['choices'][0]['message']['content'],job)
        if values!=row['scores']:raise ValueError('Recorded native parse mismatch')
        accepted.append({'score_key':job['score_key'],'score_identity':job['identity'],'status':'ok',
            'scores':values,'manifest_sha256':digest(old),'source_calibration_key':row['score_key'],
            'source_raw_sha256':hashlib.sha256(rawpath.read_bytes()).hexdigest()})
    return generations,accepted,{'generation_count':len(generations),'score_count':len(accepted),
        'new_calls':0,'source_manifest_sha256':digest(old),'judge_profile':frozen_judges()['protocol_id']}


def archive_A_summary(source_directory,calibration_directory,recipe,output):
    """Remote CPU-only A receipt; never imports a model, credentials or API client."""
    from .research import H
    from .research_evaluation import generation_manifest
    from .research_scoring import score_existing
    from .identity import configure_manifest
    from .judge_profile import profile_identity
    source=Path(source_directory);out=Path(output)
    if not out.resolve().is_relative_to('/workspace'):raise ValueError('A payloads remain remote')
    samples=read_json(source/'samples.json');previous=read_json(source/'manifest.json')
    if len(samples)!=500 or len({s['sample_id'] for s in samples})!=500 or digest(samples)!=previous['protocol']['panel_sha256']:
        raise ValueError('Expected unchanged full historical validation500')
    if any(previous['model'].get(k)!=v for k,v in H.items()):raise ValueError('Wrong released Opinion175 checkpoint')
    configure_manifest(source.parents[1]/'restored/data/identity/manifest.json')
    allreq=read_jsonl(source/'generation_requests.jsonl')
    if digest(allreq)!=previous['requests_sha256']:raise ValueError('Source request manifest differs')
    requests=[q for q in allreq if q['task']=='response']
    if len(requests)!=500:raise ValueError('Expected all 500 response outputs')
    protocol={**previous['protocol'],'tasks':['response']}
    manifest=generation_manifest(target='A',model=previous['model'],protocol=protocol,requests=requests,
        sample_count=500,deadline_unix=previous['deadline_unix'])
    manifest.update(judge_protocol=frozen_judges()['protocol_id'],judges_sha256=profile_identity(),cache_only=True)
    gens,scores,receipt=verify_public_reuse(manifest,requests,samples,source_directory=source,
        calibration_directory=calibration_directory,recipe=recipe)
    if len(gens)!=500 or len(scores)!=1000:raise ValueError('A cache incomplete; do not buy replacements')
    if (out/'manifest.json').exists() and read_json(out/'manifest.json')!=manifest:raise ValueError('A destination identity changed')
    out.mkdir(parents=True,exist_ok=True);write_json(out/'manifest.json',manifest);write_json(out/'reuse_receipt.json',receipt)
    for name,rows in [('generations.jsonl',gens),('imported_medium_scores.jsonl',scores)]:
        (out/name).write_text(''.join(__import__('json').dumps(row)+'\n' for row in rows))
    def forbidden(*a,**kw):raise RuntimeError('A-only reuse cannot invoke a model')
    result=score_existing(manifest,requests,gens,samples,frozen_judges()['evaluation'],recipe=recipe,out=out,
        complete=forbidden,reusable_scores=scores)
    result.update(condition='A',new_model_calls=0,new_gpu_calls=0,model=H,panel_n=500,
        judge_protocol=frozen_judges()['protocol_id'],source='verified_public_H_and_medium_cache',
        D_note='Existing independent H direct-state results remain the RQ1 reference; A does not feed these states to the responder.')
    write_json(out/'A_summary.json',result);return result


def completed_endpoint_scores(manifest,requests,samples,*,source_directory,recipe):
    """Rebind completed native A/B scores to a new path/panel; never call a Judge."""
    import math
    source=Path(source_directory);old=read_json(source/'manifest.json')
    from .judge_profile import profile_identity
    current=profile_identity()
    training_only_change=(frozen_judges()['protocol_id']=='humanlm-research-gptoss120-cerebras-train-crusoe-eval-v2' and old.get('judges_sha256')=='ad61fe250b3d9bf666fd0bab11bd9a5c847e528d07aa00bdea0b774579c1e8ae')
    if manifest.get('judges_sha256')!=current or (old.get('judges_sha256')!=current and not training_only_change):
        raise ValueError('Completed endpoint Judge profile differs')
    # Every actual archived evaluation Judge payload, score identity and prompt
    # is still checked below. A training-only provider change cannot alter them.
    generations,_,proof=verify_public_reuse(manifest,requests,samples,source_directory=source,recipe=recipe)
    original=read_json(source/'samples.json');oldreq=read_jsonl(source/'generation_requests.jsonl')
    oldgens=read_jsonl(source/'generations.jsonl');judge=frozen_judges()['evaluation']
    prior_jobs=score_jobs(old,oldreq,oldgens,original,judge)
    rows=read_jsonl(source/'scores.jsonl');index={row['score_key']:row for row in rows}
    if len(index)!=len(rows):raise ValueError('Duplicate completed endpoint score')
    old_jobs={(j['sample']['sample_id'],j['metric']):j for j in prior_jobs}
    accepted=[];source_hash=hashlib.sha256((source/'scores.jsonl').read_bytes()).hexdigest()
    for job in score_jobs(manifest,requests,generations,samples,judge):
        prior=old_jobs[(job['sample']['sample_id'],job['metric'])];row=index.get(prior['score_key'])
        if not row or row.get('status')!='ok' or row.get('score_identity')!=prior['identity']:
            raise ValueError('Completed endpoint score missing or identity differs; no paid fallback')
        names=['response'] if job['metric']=='response' else list(STATES)
        if set(row['scores'])!=set(names) or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1 for v in row['scores'].values()):
            raise ValueError('Invalid completed endpoint score values')
        # Actual Judge input must be unchanged, including the reference and rubric.
        for item in (job,prior):item['split']=manifest['protocol']['split']
        if scoring_prompt(job,recipe=recipe)!=scoring_prompt(prior,recipe=recipe):
            raise ValueError('Completed endpoint Judge input changed')
        accepted.append({'score_key':job['score_key'],'score_identity':job['identity'],'status':'ok',
            'scores':dict(row['scores']),'manifest_sha256':digest(old),
            'source_score_key':prior['score_key'],'source_scores_sha256':source_hash})
    return generations,accepted,{**proof,'score_count':len(accepted),'source_scores_sha256':source_hash,'new_calls':0}


def reuse_completed_endpoint(job):
    """Free workflow node after prepare-eval; reads outputs and scores already made."""
    from .research_jobs import setup,pod_path
    from .research_scoring import score_existing
    setup(job);out=pod_path(job['directory']);manifest=read_json(out/'manifest.json')
    requests=read_jsonl(out/'generation_requests.jsonl');samples=read_json(out/'samples.json')
    generations,scores,proof=completed_endpoint_scores(manifest,requests,samples,
        source_directory=pod_path(job['source_directory']),recipe=pod_path(job['recipe']))
    if job.get('source_scores_sha256') and proof['source_scores_sha256']!=job['source_scores_sha256']:
        raise ValueError('Completed endpoint score file differs from verified result')
    actual={g['cache_key']:g for g in read_jsonl(out/'generations.jsonl')}
    if len(actual)!=len(generations) or any(actual.get(g['cache_key'],{}).get('generation_sha256')!=g['generation_sha256'] or actual.get(g['cache_key'],{}).get('parsed')!=g['parsed'] for g in generations):
        raise ValueError('Prepared endpoint outputs differ from completed source')
    def forbidden(*args,**kwargs):raise RuntimeError('Completed A/B reuse cannot call a model or Judge')
    result=score_existing(manifest,requests,generations,samples,frozen_judges()['evaluation'],
        recipe=pod_path(job['recipe']),out=out,complete=forbidden,reusable_scores=scores)
    result.update(reuse=proof,new_model_calls=0,new_gpu_calls=0,new_Judge_calls=0)
    write_json(out/'completed_reuse_receipt.json',result);return result
