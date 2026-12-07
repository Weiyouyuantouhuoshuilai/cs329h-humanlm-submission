"""New-protocol scoring with native prompts/parsers and resumable per-job evidence."""
import hashlib,json,sys,time,uuid
from pathlib import Path
from .io import digest,read_jsonl,append_jsonl,write_json
from .protocol import STATES
from .identity_mode import canonicalize_target_authors
from .research_protocol import judge_prompt
from .official_judge import group,evaluation

def score_jobs(manifest,requests,generations,samples,judge):
    """Bind generated outputs and reference replies to their metric-specific Judge requests."""
    req={q['cache_key']:q for q in requests};by_id={s['sample_id']:s for s in samples};seen=set();jobs=[]
    if digest(requests)!=manifest['requests_sha256'] or len(req)!=manifest['request_count']:raise ValueError('Request manifest mismatch')
    for g in generations:
        key=g['cache_key']
        if key in seen or key not in req:raise ValueError('Duplicate/unrequested generation')
        seen.add(key);q=req[key]
        from .research_evaluation import input_identity
        if q.get('input_sha256')!=input_identity(by_id[q['sample_id']]):raise ValueError('Scoring sample differs from generated input')
        if any(g.get(k)!=v for k,v in q.items()):raise ValueError('Generation identity mismatch')
        if g.get('status')=='generated' and hashlib.sha256(g['raw_generation'].encode()).hexdigest()!=g['generation_sha256']:raise ValueError('Raw generation hash mismatch')
        metrics=['response','response_states'] if q['task']=='response' else ['direct_'+q['task']]
        for metric in metrics:
            identity={'generation_key':key,'generation_sha256':g.get('generation_sha256'),'metric':metric,
                      'judge':judge,'parsed_sha256':digest(g.get('parsed')),'request_protocol_hash':q['protocol_hash'],
                      'reference_sha256':digest(by_id[q['sample_id']]['completion'])}
            jobs.append({'score_key':digest(identity),'identity':identity,'generation':g,'sample':by_id[q['sample_id']],'metric':metric})
    if seen!=set(req):raise ValueError('Incomplete generation set; preserve missingness before scoring')
    return jobs

def scoring_prompt(job,*,recipe):
    """Render the selected native rubric for an overall, response-state, or direct-state score."""
    g=job['generation'];metric=job['metric'];sample=job['sample'];candidate=g['parsed']['value']
    scope='train' if job.get('split')=='train' else 'evaluation'
    if metric=='response':
        # Standalone-r has a different response description; reuse native renderer.
        from .training_reward import group_prompt
        from .protocol import messages_for
        sample=canonicalize_target_authors(sample,split=scope)
        description=json.loads((Path(recipe)/'state_config/r.json').read_text())['response']['desc']
        return group_prompt([candidate],sample['completion'],{'raw_prompt':json.dumps(messages_for(sample)),'state_name':'response','state_desc':description})
    return judge_prompt(sample,g['task'] if metric.startswith('direct_') else metric,candidate,identity_scope=scope)

def parse_result(raw,job):
    """Parse the Judge reply using the native metric-specific extraction and score mapping."""
    g=job['generation']
    return {g['task']:group(raw,1)[0]['score']} if job['metric'].startswith('direct_') else evaluation(raw,job['metric'],STATES)

def score_existing(manifest,requests,generations,samples,judge,*,recipe,out,complete,max_attempts=5,reusable_scores=()):
    """complete is injected; only the paid CLI supplies an authenticated API client."""
    if type(max_attempts) is not int or max_attempts<=0:raise ValueError('Positive finite attempt ceiling required')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (out/'score.writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        jobs=score_jobs(manifest,requests,generations,samples,judge)
        accepted={x['score_key']:x for x in read_jsonl(out/'scores.jsonl')};missing=[];results=[]
        allowed={j['score_key'] for j in jobs}
        if set(accepted)-allowed:raise ValueError('Stale score cache')
        previous=read_jsonl(out/'score_attempts.jsonl')
        # A gateway429 without execution/usage is not a paid scoring attempt.
        transport_rejected={x['attempt_id'] for x in read_jsonl(out/'score_errors.jsonl') if x.get('error_type')=='RateLimitRejected'}
        reuse={}
        for row in reusable_scores:
            if row.get('score_key') in reuse and row!=reuse[row['score_key']]:raise ValueError('Conflicting reused scores')
            reuse[row.get('score_key')]=row
        for job in jobs:
            key=job['score_key'];g=job['generation'];metric=job['metric'];job['split']=manifest['protocol']['split']
            base={'score_key':key,'sample_id':g['sample_id'],'task':g['task'],'metric':metric,
                  'manifest_sha256':digest(manifest),'model_identity':manifest['model_identity'],'score_identity':job['identity']}
            if key in accepted:
                if any(accepted[key].get(k)!=v for k,v in base.items()):raise ValueError('Stale accepted score metadata')
                results.append(accepted[key]);continue
            if key in reuse:
                old=reuse[key]
                if old.get('score_identity')!=job['identity'] or old.get('status')!='ok':raise ValueError('Reused score identity mismatch')
                item={**base,'status':'ok','scores':old['scores'],'origin':'verified_existing_score','source_manifest_sha256':old['manifest_sha256']}
                append_jsonl(out/'scores.jsonl',item);results.append(item);continue
            if g.get('status')!='generated':
                item={**base,'status':'missing','reason':g.get('status','generation_failure')};missing.append(item);continue
            names=[g['task']] if metric.startswith('direct_') else list(STATES) if metric=='response_states' else ['response']
            candidate=g['parsed'].get('value')
            if not candidate:values={n:0. for n in names};origin='official_empty_fast_path'
            elif g['task']=='response' and candidate.strip()==job['sample']['completion'].strip():values={n:1. for n in names};origin='official_exact_response_fast_path'
            else:
                values=None;origin='official_judge';prompt=scoring_prompt(job,recipe=recipe)
                paid=[x for x in previous if x['score_key']==key and x.get('paid',True) and x['attempt_id'] not in transport_rejected]
                # Replay any already paid raw responses before permitting another call.
                for old in paid:
                    rawfile=out/'judge_raw'/(old['attempt_id']+'.json')
                    if rawfile.exists():
                        try:values=parse_result(json.loads(rawfile.read_text())['raw'],job);break
                        except (ValueError,KeyError,TypeError):pass
                attempts=len(paid)
                while values is None and attempts<max_attempts:
                    aid=uuid.uuid4().hex;attempts+=1
                    append_jsonl(out/'score_attempts.jsonl',{'score_key':key,'attempt_id':aid,'paid':True,'status':'started'})
                    try:
                        raw=complete(prompt,judge,metric+'|'+key)
                        write_json(out/'judge_raw'/(aid+'.json'),{'raw':raw,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()})
                        values=parse_result(raw,job)
                    except Exception as exc:
                        if type(exc).__name__ in ('BudgetExceeded','GatewayAccessError'):raise
                        append_jsonl(out/'score_errors.jsonl',{**base,'attempt_id':aid,'error_type':type(exc).__name__})
                        if type(exc).__name__=='RateLimitRejected':
                            # complete() enforces the shared cooldown, request cap and deadline.
                            attempts-=1
                            continue
                if values is None:missing.append({**base,'status':'missing','reason':'parse_or_transport_attempt_limit'});continue
            item={**base,'status':'ok','scores':values,'origin':origin};append_jsonl(out/'scores.jsonl',item);results.append(item)
        write_json(out/'missing.json',missing)
        summary={'requested':len(jobs),'accepted':len(results),'missing':len(missing),'manifest_sha256':digest(manifest),
                 'metrics':{},'missing_not_zero':True}
        for job in jobs:
            metric=job['metric'];rows=[v for v in results if v['metric']==metric]
            names=list(STATES) if metric=='response_states' else [job['generation']['task']]
            if metric not in summary['metrics']:summary['metrics'][metric]={n:{'mean':sum(v['scores'][n] for v in rows)/len(rows) if rows else None,'n':len(rows),'missing':sum(j['metric']==metric for j in jobs)-len(rows)} for n in names}
        write_json(out/'summary.json',summary)
        return summary
