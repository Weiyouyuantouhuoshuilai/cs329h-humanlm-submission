"""Small, auditable artifact handoffs for RQ2; no cloud or model clients."""
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
from .io import digest, read_json, write_json
from .research_execution import pod_only


def select_pool(job):
    """Freeze an ordered prefix of the already native-shuffled training subset."""
    from .research_jobs import pod_path
    pod_only(job['project_root'])
    rows = read_json(pod_path(job['samples_file']))
    source = read_json(pod_path(job['source_manifest_file']))
    if source.get('samples_sha256') != digest(rows):
        raise ValueError('Training source manifest does not match actual samples')
    spec = source['source']
    if (spec['repository'], spec['revision'], spec['split']) != (
        'snap-stanford/humanual-opinion', '26afa1a5cfbc2d4318be56ffe0851c29e1b38b81', 'train'
    ) or source.get('selection') != 'shuffle42_take50percent':
        raise ValueError('Expected pinned native shuffle42 / 50 percent train source')
    count = job['rows']
    if type(count) is not int or not 0 < count <= len(rows):
        raise ValueError('Pool size outside frozen training source')
    from . import training_data
    training_data.RECIPE=pod_path(job['recipe'])
    _,valid_persona=training_data.upstream_mapper()
    valid=[];rejected=[]
    for row in rows:
        persona=json.loads(row['persona']) if isinstance(row['persona'],str) else row['persona']
        with contextlib.redirect_stdout(io.StringIO()):
            keep=valid_persona(persona) if isinstance(persona,dict) else isinstance(persona,str)
        (valid if keep else rejected).append(row)
    if len(valid)<count:
        raise ValueError('Not enough rows after native persona validity filtering')
    chosen = copy.deepcopy(valid[:count])
    ids = [row['sample_id'] for row in chosen]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate training pool IDs')
    dest = pod_path(job['output'])
    if dest.exists():
        raise FileExistsError('Never overwrite a frozen training pool')
    receipt = {'source': spec, 'parent_source_sha256': digest(source),
               'parent_samples_sha256': digest(rows), 'samples_sha256': digest(chosen),
               'rows': count, 'sample_ids': ids, 'selection': 'native_persona_filter_then_ordered_prefix',
               'persona_filter_rejected':len(rejected),'persona_filter_accepted':len(valid),
               'mapper_source_sha256':hashlib.sha256((training_data.RECIPE/'process_dataset.py').read_bytes()).hexdigest(),
               'independent_of_rewards': True, 'test_accessed': False}
    write_json(dest / 'samples.json', chosen)
    write_json(dest / 'source_manifest.json', receipt)
    return {'samples_file': str(dest / 'samples.json'),
            'source_manifest_file': str(dest / 'source_manifest.json'), 'rows': count,
            'sample_ids_sha256': digest(ids)}


def task_eligibility(job):
    """Count fully rendered task prompts with the actual Pod-local tokenizer."""
    from .research_jobs import setup, pod_path
    from .research_data import map_samples, training_messages
    from .protocol import render_prompt
    from .research_adapters import common_eligible
    from . import training_data
    from transformers import AutoTokenizer
    setup(job)
    training_data.RECIPE = pod_path(job['recipe'])
    rows = map_samples(read_json(pod_path(job['samples_file'])), split='train')
    tokenizer = AutoTokenizer.from_pretrained(str(pod_path(job['model_path'])),
                                            local_files_only=True, trust_remote_code=False)
    variants = {task: {row['extra_info']['research_sample_id']:
                      render_prompt(training_messages(row, task, recipe=job['recipe']), task)
                      for row in rows} for task in job['active_tasks']}
    result = common_eligible(variants, lambda text: len(tokenizer.encode(text, add_special_tokens=False)))
    result['source_order_sha256'] = digest([row['extra_info']['research_sample_id'] for row in rows])
    out = pod_path(job['output'])
    if out.exists():
        raise FileExistsError('Frozen eligibility already exists')
    write_json(out, result)
    return {'eligible': result['eligible'], 'total': result['total'], 'receipt_sha256': digest(result)}


def freeze_training(job):
    """Bind real data/cache identities; preserve one science hash across stop prefixes."""
    from .research_jobs import setup, pod_path
    from .research import validate
    from .research_runtime import compile_launch
    from .research_data import native_exposure_trace
    setup(job)
    config = copy.deepcopy(job['config'])
    if config.get('experiment_family')=='rq3':
        from .rq3.config import validate
    bindings = copy.deepcopy(job['bindings'])
    tm = read_json(pod_path(job['training_manifest']))
    identity = pod_path(job['identity_manifest'])
    if tm.get('status') != 'ready':
        raise ValueError('Training and validation bundle must be complete')
    s = config['science']
    if tm['active_tasks'] != s['active_tasks']:
        raise ValueError('Training bundle task exposure differs from run')
    s['identity_manifest_sha256'] = hashlib.sha256(identity.read_bytes()).hexdigest()
    if tm['identity'].get('identity_fix',True)!=s.get('identity_fix',True):
        raise ValueError('Dataset identity mode differs from run')
    if tm['identity']['manifest_sha256'] != s['identity_manifest_sha256']:
        raise ValueError('Dataset was mapped using a different identity table')
    s['training_manifest_sha256'] = digest(tm)
    if s['conditioning']:
        cache = read_json(pod_path(job['cache_file']))
        s['state_cache_sha256'] = digest(cache)
    elif job.get('cache_file'):
        raise ValueError('Unconditioned control must not receive a state cache')
    # A full-horizon receipt prevents later steps from silently repeating data.
    count = len(tm['ids']) * len(s['active_tasks'])
    if count // 32 < s['horizon']:
        raise ValueError('Eligible frozen pool cannot support the full one-epoch horizon')
    checkpoints = job['checkpoints']
    if config.get('experiment_family')=='rq3':
        valid=bool(checkpoints) and checkpoints==sorted(set(checkpoints)) and all(type(n) is int and 0<n<=s['horizon'] for n in checkpoints)
    else:
        valid=bool(checkpoints) and checkpoints==sorted(set(checkpoints)) and all(type(n) is int and 0<n<=s['horizon'] for n in checkpoints) and checkpoints[-1]==s['horizon']
    if not valid:
        raise ValueError('Explicit valid checkpoint schedule required')
    out = pod_path(job['output'])
    if out.exists():
        raise FileExistsError('Frozen run already exists')
    # Verify files before creating a runnable configuration.
    for key in ('train_file', 'val_file'):
        path = pod_path(bindings[key]); expected = tm['files'][path.name]
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected['sha256'] or path.stat().st_size != expected['bytes']:
            raise ValueError('Parquet changed before freezing')
    trace = native_exposure_trace(tm['ids'], s['active_tasks'], steps=s['horizon'], seed=s['seed'])
    configs = {}; science_hashes = set()
    for step in checkpoints:
        variant = copy.deepcopy(config); variant['execution']['stop_step'] = step
        validate(variant)
        spec = compile_launch(variant, bindings)
        if spec['missing_assets']:
            raise ValueError('Missing actual run identities')
        science_hashes.add(spec['science_sha256'])
        configs[str(step)] = str(out / f'config-stop-{step}.json')
    if len(science_hashes) != 1:
        raise ValueError('Stop prefixes changed science')
    for step in checkpoints:
        variant = copy.deepcopy(config); variant['execution']['stop_step'] = step
        write_json(configs[str(step)], variant)
    write_json(out / 'bindings.json', bindings)
    write_json(out / 'exposure_trace.json', trace)
    receipt = {'config_files': configs, 'bindings_file': str(out / 'bindings.json'),
               'science_sha256': next(iter(science_hashes)), 'training_manifest_sha256': digest(tm),
               'sample_order_sha256': digest(tm['ids']), 'exposure_sha256': trace['exposures_sha256'],
               'training_batches_per_epoch': count // 32, 'formal_horizon': s['horizon'],
               'optimizer_updates': 8 * s['horizon'], 'actual_gpu_validation': 'pending'}
    write_json(out / 'freeze_receipt.json', receipt)
    return receipt


def analyze_pairs(job):
    from .research_jobs import setup, pod_path
    from .research_analysis import paired_response_difference
    from .io import read_jsonl
    setup(job)
    samples = read_json(pod_path(job['samples_file']))
    scores = {name: read_jsonl(pod_path(path)) for name, path in job['scores'].items()}
    comparisons = {}
    for left, right in job['comparisons']:
        comparisons[left + '-' + right] = paired_response_difference(
            scores[left], scores[right], samples, draws=job.get('bootstrap_draws', 5000),
            extra_confidence_levels=(1 - .05 / len(job['comparisons']),))
    from .protocol import STATES
    auxiliary={}
    for dimension in STATES:
        projected={name:[{**row,'metric':'response','scores':{'response':row['scores'][dimension]}}
                         for row in rows if row.get('metric')=='response_states' and row.get('status')=='ok'
                         and dimension in row.get('scores',{})] for name,rows in scores.items()}
        auxiliary[dimension]={left+'-'+right:paired_response_difference(projected[left],projected[right],samples,draws=job.get('bootstrap_draws',5000))
                              for left,right in job['comparisons']}
    result = {'comparisons': comparisons, 'auxiliary_response_states':auxiliary,
              'auxiliary_intervals':'exploratory 95 percent; not corrected confirmatory endpoints', 'primary_metric': 'response',
              'family': job.get('family', 'exploratory'), 'judge_calls': 0,
              'scope': 'paired intersection with coverage; not unpaired aggregate means'}
    out = pod_path(job['output'])
    if out.exists():
        raise FileExistsError('Analysis output already exists')
    write_json(out, result)
    return result


def verify_inputs(job):
    """Read external receipts/small inputs; full weight verification stays in preflight."""
    from .research_jobs import setup, pod_path
    from .research import Q, H
    project=setup(job); assets=job['assets']; result={}
    judges=read_json(project/'configs/training_judges.json')
    if digest(judges)!=job['judges_sha256']:
        raise ValueError('Frozen Judge configuration does not match frozen workflow')
    for label,model in [('Q',Q),('H',H)]:
        if label not in job.get('required_models',['Q','H']):continue
        receipt=read_json(pod_path(assets[label+'_model_receipt']))
        if receipt.get('status')!='passed' or receipt.get('model')!=model or not receipt.get('files'):
            raise ValueError('Pinned public model receipt missing or wrong initialization')
        if receipt.get('model_identity')!=digest({**model,'path':assets[label+'_model_path']}):
            raise ValueError('Public model receipt path identity differs')
        result[label+'_model_receipt_sha256']=digest(receipt)
    samples=read_json(pod_path(assets['validation_samples']))
    if len(samples)!=500 or len({s['sample_id'] for s in samples})!=500:
        raise ValueError('Expected historical unique validation500')
    panel_manifest=read_json(pod_path(assets['validation_source_manifest']))
    if panel_manifest.get('samples_sha256')!=digest(samples):
        raise ValueError('Historical validation panel identity mismatch')
    result.update(validation_sha256=digest(samples), judge_config_sha256=digest(judges),
                  full_weight_checks='pending_preflight_and_submit', gpu_validation='pending')
    return result
