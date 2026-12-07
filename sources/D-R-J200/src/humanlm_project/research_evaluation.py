"""Prepare immutable evaluation requests on the Pod. No model or API imports."""
import copy,hashlib,json,re
from pathlib import Path,PurePosixPath
from .io import digest
from .protocol import STATE_CONFIG,render_prompt
from .official_persona import format_persona
from .research_protocol import policy_messages,protocol_fingerprint
from .research_adapters import append_states,verified_bundle

DECODING={"temperature":.4,"top_p":1.,"top_k":-1,"n":1,"max_new_tokens":1024,"seed":0,"no_repeat_ngram_size":4}

def input_identity(sample):
    return digest({k:sample[k] for k in ('user_id','persona','prompt')})

def requests_for(samples, model, *, split, recipe, tasks, cache_records=None, expected_cache=None):
    """Create generation requests for the chosen tasks, using cached states only for conditioned replies."""
    import sys
    # Reuse the existing audited standalone-r renderer, rather than inventing a prompt.
    evaluation=Path(__file__).resolve().parents[2]/'evaluation'
    if str(evaluation) not in sys.path:sys.path.insert(0,str(evaluation))
    from paper_native import template
    if split not in ('train','validation','test'):raise ValueError('Explicit split required')
    if not tasks or len(set(tasks))!=len(tasks) or any(t not in STATE_CONFIG for t in tasks):raise ValueError('Unknown/duplicate tasks')
    if cache_records is not None and (tasks!=['response'] or expected_cache is None):raise ValueError('Conditioning requires response-only and explicit cache identity')
    scope='train' if split=='train' else 'evaluation'
    ids=[s['sample_id'] for s in samples]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate sample IDs')
    protocol={'identity_protocol':protocol_fingerprint(),'response_prompt':'standalone_r',
              'r_config_sha256':hashlib.sha256((Path(recipe)/'state_config/r.json').read_bytes()).hexdigest(),
              'r_template_sha256':hashlib.sha256((Path(recipe)/'system_prompts/base.txt').read_bytes()).hexdigest(),
              'native_parser_sha256':hashlib.sha256((Path(recipe)/'reward_function.py').read_bytes()).hexdigest(),
              'decoding':DECODING,'split':split,'tasks':tasks,'conditioning':cache_records is not None,
              'panel_sha256':digest(samples),'conditioning_cache_protocol':expected_cache if cache_records is not None else None,
              'conditioning_bundle_manifest_sha256':digest(cache_records) if cache_records is not None else None}
    if cache_records is not None:
        from .conditioning_prompt import identity
        protocol['conditioning_prompt']=identity()
    result=[]
    for sample in samples:
        for task in tasks:
            messages=policy_messages(sample,task,identity_scope=scope)
            bundle_sha=None
            if task=='response':
                persona=json.loads(sample['persona']) if isinstance(sample['persona'],str) else sample['persona']
                messages[0]['content']=template(recipe).format(persona=format_persona(persona))
                if cache_records is not None:
                    sid=sample['sample_id']
                    expected={**expected_cache,'split':split,'sample_id':sid,'input_sha256':input_identity(sample)}
                    bundle=verified_bundle(cache_records[sid],expected)
                    messages[0]['content']=append_states(messages[0]['content'],bundle);bundle_sha=digest(bundle)
            request={'sample_id':sample['sample_id'],'row_hash':sample['row_hash'],'task':task,
                     'prompt':render_prompt(messages,task),'input_sha256':input_identity(sample),'model_identity':digest(model),
                     'protocol_hash':request_protocol_identity(protocol),'bundle_sha256':bundle_sha}
            request['cache_key']=digest(request);result.append(request)
    return protocol,result


def generation_manifest(*, target, model, protocol, requests, sample_count, deadline_unix):
    """Describe the request batch, ordered panel, model identity, and frozen decoding protocol."""
    import math
    if isinstance(deadline_unix,bool) or not isinstance(deadline_unix,(float,int)) or not math.isfinite(deadline_unix) or deadline_unix<=0:raise ValueError('Explicit finite deadline required')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',target):raise ValueError('Unsafe target')
    if not requests or len({q['cache_key'] for q in requests})!=len(requests):raise ValueError('Empty/duplicate requests')
    if any(q['protocol_hash']!=request_protocol_identity(protocol) or q['model_identity']!=digest(model) for q in requests):raise ValueError('Mixed model/protocol requests')
    if len({q['sample_id'] for q in requests})!=sample_count:raise ValueError('Sample count mismatch')
    return {'target':target,'model':copy.deepcopy(model),'model_identity':digest(model),'protocol':protocol,
            'decoding':DECODING,'request_count':len(requests),'sample_count':sample_count,
            'requests_sha256':digest(requests),'deadline_unix':deadline_unix,
            'evaluation_backend':'modal','judge_calls_on_gpu':0}


def offload_plan(manifest, *, pod_output, modal_prefix):
    """Direct cloud transfer contract, no SDK imports or job submission."""
    pod=PurePosixPath(pod_output);remote=PurePosixPath(modal_prefix);model=PurePosixPath(manifest['model']['path'])
    for path in (pod,model):
        if not path.is_relative_to('/workspace') or '..' in path.parts:raise ValueError('Payload must originate on Pod /workspace')
    if not remote.is_absolute() or '..' in remote.parts:raise ValueError('Unsafe Modal prefix')
    if not str(model).startswith('/workspace/humanlm-cache/'):raise ValueError('Model must be in shared remote cache layout')
    return {'dispatch_host':'runpod','backend':'modal','manifest_sha256':digest(manifest),
            'upload_directories':[{'source':str(model),'destination':str(model.relative_to('/workspace/humanlm-cache'))}],
            'upload_files':[{'source':str(pod/name),'destination':str(remote/name)} for name in ('manifest.json','generation_requests.jsonl')],
            'return_files':[{'source':str(remote/name),'destination':str(pod/name)} for name in ('generations.jsonl','generation_result.json','no_repeat_runtime.jsonl')],
            'local_payload_relay':False,'submit_authorized':False,'worker':'continuation_worker.generate',
            'required_next_checks':['immutable model export hashes','Modal image/module CPU probe','global compute reservation','existing call lookup before spawn','worker source path/parser binding']}


def authorization_protocol_identity(protocol):
    # Frozen predictor/decode/parser and panel are binding; sampled state text is
    # checked against its cache receipt when generated, rather than pre-guessed.
    return digest({k:v for k,v in protocol.items() if k!='conditioning_bundle_manifest_sha256'})


def request_protocol_identity(protocol):
    # A panel expansion or different requested task set does not change an
    # otherwise identical sample/model/prompt/decode request.
    return digest({k:v for k,v in protocol.items() if k not in ('panel_sha256','conditioning_bundle_manifest_sha256','tasks')})

def reusable_generations(requests,existing):
    expected={q['cache_key']:q for q in requests};accepted={}
    for g in existing:
        q=expected.get(g.get('cache_key'))
        if q is None:continue
        if any(g.get(k)!=v for k,v in q.items()):raise ValueError('Candidate reuse identity mismatch')
        if g.get('status')!='generated':continue
        if hashlib.sha256(g['raw_generation'].encode()).hexdigest()!=g['generation_sha256']:raise ValueError('Candidate reuse raw hash mismatch')
        if g['cache_key'] in accepted and accepted[g['cache_key']]!=g:raise ValueError('Conflicting reused generations')
        accepted[g['cache_key']]=g
    return [accepted[q['cache_key']] for q in requests if q['cache_key'] in accepted]
