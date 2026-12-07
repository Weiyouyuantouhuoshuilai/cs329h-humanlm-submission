"""Native mapper, frozen bundles and final-input eligibility; no cloud/model calls."""
import contextlib,copy,io,json
from pathlib import Path
from .io import digest,write_json
from .identity_mode import canonicalize_target_authors,identity_fingerprint
from .research_evaluation import input_identity
from .research_adapters import append_states,verified_bundle,common_eligible
from .protocol import STATE_CONFIG,render_prompt

def build_state_cache(samples,requests,generations,*,split,predictor,expected_protocol,manifest):
    """Build a split-bound cache of six parsed predictor outputs per eligible sample."""
    from .research_adapters import cache_identity
    if any(manifest['model'].get(k)!=v for k,v in predictor.items()):raise ValueError('Cache predictor revision differs from generated model')
    if digest(requests)!=manifest['requests_sha256']:raise ValueError('Cache request manifest mismatch')
    from .research_evaluation import request_protocol_identity
    actual_protocol={'prompt_sha256':request_protocol_identity(manifest['protocol']),'decoding':manifest['decoding'],'parser':manifest['protocol']['native_parser_sha256']}
    if expected_protocol!=actual_protocol:raise ValueError('Cache protocol identity differs from actual generation')
    by_id={s['sample_id']:s for s in samples};req={q['cache_key']:q for q in requests};records={};seen=set()
    if len(req)!=len(requests) or len(by_id)!=len(samples):raise ValueError('Duplicate samples/requests')
    for g in generations:
        key=g['cache_key']
        if key in seen or key not in req:raise ValueError('Duplicate/unrequested generation')
        seen.add(key);q=req[key]
        if q.get('input_sha256')!=input_identity(by_id[q['sample_id']]) or q['model_identity']!=manifest['model_identity'] or q['protocol_hash']!=request_protocol_identity(manifest['protocol']):raise ValueError('Cache source/model/protocol mismatch')
        if any(g.get(k)!=v for k,v in q.items()):raise ValueError('Generation/request identity mismatch')
        if g.get('status')!='generated' or not g.get('parsed',{}).get('value'):continue
        if q['task']=='response':continue
        sid=q['sample_id'];row=records.setdefault(sid,{})
        if q['task'] in row:raise ValueError('Duplicate state dimension')
        row[q['task']]=g['parsed']['value']
    output={};missing=[]
    for sid,sample in by_id.items():
        states=records.get(sid,{})
        if set(states)!=set(STATE_CONFIG)-{'response'}:missing.append(sid);continue
        identity=cache_identity(split=split,sample_id=sid,input_sha256=input_identity(sample),predictor=predictor,**expected_protocol)
        output[sid]={'identity':identity,'cache_key':digest(identity),'states':states,'status':'ok'}
    return output,{'complete':len(output),'missing_ids':missing,'split':split,'records_sha256':digest(output)}

def verify_weekend_training_rows(samples, manifest):
    """Compare the unmodified normalized rows to the weekend selected row order."""
    from .training_data import normalize
    expected=[row["row_hash"] for row in manifest["selected"]]
    actual=[]
    for sample in samples:
        raw={k:v for k,v in sample.items() if k not in ("sample_id","source_row","row_hash")}
        actual.append(digest(normalize(copy.deepcopy(raw))))
    if actual!=expected:
        raise ValueError("Training rows/order differ from the weekend manifest")
    return {"rows":len(actual),"ordered_raw_row_hashes_sha256":digest(actual)}

def map_samples(samples,*,split,cache_records=None,expected_cache=None):
    """Map benchmark rows with the selected identity policy before rendering model inputs."""
    from .training_data import upstream_mapper,normalize
    mapper,_=upstream_mapper()
    with contextlib.redirect_stdout(io.StringIO()):fn=mapper.make_map_fn('train' if split=='train' else 'val')
    rows=[];ids=[]
    for index,sample in enumerate(samples):
        sid=sample['sample_id']
        if sid in ids:raise ValueError('Duplicate sample ID')
        ids.append(sid)
        normalized=normalize(copy.deepcopy(sample))
        fixed=canonicalize_target_authors(normalized,split='train' if split=='train' else 'evaluation')
        row=fn(fixed,index);info=row['extra_info'];info['research_sample_id']=sid
        info['research_input_sha256']=input_identity(sample)
        if cache_records is not None:
            expected={**expected_cache,'split':split,'sample_id':sid,'input_sha256':input_identity(sample)}
            verified_bundle(cache_records[sid],expected)
            info['research_state_identity']=expected;info['research_state_cache']=copy.deepcopy(cache_records[sid])
        rows.append(row)
    return rows

def training_messages(row,task,*,recipe,conditioned=False):
    """Render the task prompt and inject the cached six-state bundle when conditioning is active."""
    from .official_persona import format_persona
    config=json.loads((Path(recipe)/'state_config/sebvgcr.json').read_text())
    template=(Path(recipe)/'state_config'/config[task]['system_prompt']).resolve().read_text().strip()
    info=copy.deepcopy(row['extra_info']);persona=info['persona']
    info['persona']=format_persona(json.loads(persona) if isinstance(persona,str) else persona)
    system=template.format(**info)
    if conditioned:
        if task!='response':raise ValueError('Conditioned response only')
        system=append_states(system,verified_bundle(info['research_state_cache'],info['research_state_identity']))
    messages=copy.deepcopy(row['prompt'])
    if messages and messages[0]['role']=='system':messages[0]['content']=system
    else:messages.insert(0,{'role':'system','name':'','content':system})
    return messages

def matched_eligibility(conditions,token_count,*,recipe,max_tokens=5120):
    """Record sample IDs that fit the existing input limit and report excluded rows without truncation."""
    variants={}
    for name,c in conditions.items():
        variants[name]={row['extra_info']['research_sample_id']:render_prompt(training_messages(row,'response',recipe=recipe,conditioned=c['conditioned']),'response') for row in c['rows']}
    return common_eligible(variants,token_count,max_tokens)

def write_training_bundle(rows,destination,*,active_tasks,source_manifest,eligibility=None):
    """Pod-only production output. No local dataset or checkpoint creation."""
    dest=Path(destination).resolve()
    if not dest.is_relative_to('/workspace'):raise ValueError('Training data must be written on Pod /workspace')
    if dest.exists():raise FileExistsError('Never overwrite frozen training bundle')
    if eligibility is not None:
        keep=set(eligibility['sample_ids']);rows=[x for x in rows if x['extra_info']['research_sample_id'] in keep]
    if not rows:raise ValueError('No eligible rows')
    import pyarrow as pa
    import pyarrow.parquet as pq
    dest.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows),dest/'train.parquet')
    manifest={'rows_sha256':digest(rows),'ids':[x['extra_info']['research_sample_id'] for x in rows],
              'active_tasks':active_tasks,'source':source_manifest,'identity':identity_fingerprint(),
              'eligibility':eligibility,'full_reward_schema':list(STATE_CONFIG)}
    import hashlib
    with (dest/'train.parquet').open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
    manifest['files']={'train.parquet':{'bytes':(dest/'train.parquet').stat().st_size,'sha256':sha}}
    manifest['status']='training_only_validation_pending'
    write_json(dest/'manifest.json',manifest)
    return manifest


def native_exposure_trace(row_ids,active_tasks,*,steps,seed=0):
    """Use the actual torchdata sampler from native VERL; no reimplemented RNG."""
    import itertools,torch,torchdata
    from torchdata.stateful_dataloader.sampler import RandomSampler
    if len(row_ids)!=len(set(row_ids)) or not row_ids:raise ValueError('Unique frozen row IDs required')
    size=len(row_ids)*len(active_tasks)
    count=steps*32
    if count>size:raise ValueError('Requested prefix crosses epoch; explicit multi-epoch trace needed')
    class Pool:
        def __len__(self):return size
    gen=torch.Generator().manual_seed(seed)
    sampler=RandomSampler(Pool(),generator=gen)
    indices=list(itertools.islice(iter(sampler),count))
    exposures=[{'position':i,'step':i//32+1,'sample_id':row_ids[v%len(row_ids)],'task':active_tasks[v//len(row_ids)]} for i,v in enumerate(indices)]
    return {'row_ids_sha256':digest(row_ids),'active_tasks':active_tasks,'seed':seed,'steps':steps,
            'torch_version':torch.__version__,'torchdata_version':torchdata.__version__,'exposures':exposures,
            'exposures_sha256':digest(exposures),'optimizer_updates':steps*8}
