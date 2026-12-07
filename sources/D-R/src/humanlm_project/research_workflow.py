"""RQ2 declarative DAG compiler and one-step runner. No execution at import/compile.

Templates contain only explicit paths or references to successful parent receipts.
The runner delegates scientific work to research_jobs; it does not replace VERL.
"""
import argparse
import copy
import fcntl
import hashlib
import json
import re
import time
from contextlib import ExitStack
from pathlib import Path
from .io import digest, read_json, write_json
from .research import H, Q, STATES, preset

PAID = {'probe-judges', 'preflight', 'train', 'export', 'submit', 'collect', 'score'}
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,119}')


def ref(node, pointer):
    return {'$ref': node + '#/result/' + pointer}


def references(value):
    if isinstance(value, dict):
        if '$ref' in value:
            if set(value) != {'$ref'}:
                raise ValueError('Reference must occupy the entire JSON value')
            yield value['$ref'].split('#', 1)[0]
        else:
            for v in value.values():
                yield from references(v)
    elif isinstance(value, list):
        for v in value:
            yield from references(v)


def pointer(value, path):
    if path == '':
        return value
    if not path.startswith('/'):
        raise ValueError('JSON pointer must start with /')
    for key in path[1:].split('/'):
        key = key.replace('~1', '/').replace('~0', '~')
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def validate_graph(plan):
    nodes = plan['nodes']; ids = [n['id'] for n in nodes]
    if len(ids) != len(set(ids)) or any(not NAME.fullmatch(n) for n in ids):
        raise ValueError('Duplicate or unsafe node IDs')
    seen = set()
    for n in nodes:
        deps = n['depends_on']
        if not set(deps) <= seen or not set(references(n['job'])) <= set(deps):
            raise ValueError('Graph must be topologically ordered with explicit reference dependencies')
        if n['paid'] != (n['command'] in PAID):
            raise ValueError('Wrong paid-action label')
        seen.add(n['id'])
    if any('p0' in name.lower() or 'j-fix' in name.lower() for name in ids):
        raise ValueError('RQ2 workflow must not depend on P0/J-fix')
    return True


def source_manifest(project):
    """Hash executable project sources; exclude credentials and scientific payloads."""
    root=Path(project);files=[]
    for directory in ('src','evaluation','infra'):
        files.extend(p for p in (root/directory).rglob('*')
                     if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts
                     and p.suffix in ('.py','.sh','.txt','.json','.jinja','.yaml','.yml'))
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def compile_workflow(spec, assets, profile, judge_config):
    if spec['schema'] != 1 or not NAME.fullmatch(spec['workflow_id']):
        raise ValueError('Unsupported workflow specification')
    from .judge_profile import frozen_judges
    if judge_config != frozen_judges():raise ValueError('Use the frozen RQ1/2/3 Judge profile')
    if digest(judge_config) != spec['judges_sha256']:
        raise ValueError('Frozen Judge profile changed; explicitly version the workflow')
    for part in ('training', 'evaluation'):
        if judge_config[part]['canonical_model'] != spec['judges'][part]:
            raise ValueError('Judge snapshot mismatch')
    if spec['split'] != 'validation' or spec['panel_size'] != 500:
        raise ValueError('This plan prepares validation500, not formal test')
    for condition in ('C','N'):
        horizon=preset(condition,'validate-prefix')['science']['horizon']
        stops=spec['checkpoints'][condition];exports=spec['export_steps'][condition]
        if stops!=sorted(set(stops)) or stops[:2]!=[2,3] or stops[-1]!=horizon or not set(exports)<=set(stops) or horizon not in exports:
            raise ValueError('Invalid bounded checkpoint/export schedule')
    if type(spec['training_pool_rows']) is not int or spec['training_pool_rows']<1600:
        raise ValueError('Training pool must permit the C/N full50 horizon')
    from .conditioning_prompt import identity as conditioning_identity
    if spec.get('conditioning_prompt')!=conditioning_identity():raise ValueError('Conditioning prompt identity differs from approved version')
    root = assets['storage_root']; project = assets['project_root']
    for path in (root, project, assets['workflow_root']):
        if not path.startswith('/workspace/') or '..' in Path(path).parts:
            raise ValueError('Remote assets remain on Pod /workspace')
    base = {'project_root': project, 'identity_manifest': assets['identity_manifest'],
            'recipe': assets['recipe']}
    nodes = []

    def add(name, command, job, deps=(), expect=None, gpu_ids=()):
        node = {'id': name, 'command': command, 'job': {**base, **job},
                'depends_on': sorted(set(deps) | set(references(job))),
                'paid': command in PAID, 'gpu_ids': list(gpu_ids), 'expect': expect or {}}
        nodes.append(node)
        return name

    inputs = add('inputs', 'verify-workflow-inputs', {'assets': assets, 'judges_sha256': spec['judges_sha256'], 'required_models':['H']})
    pool = add('pool', 'select-pool', {'samples_file': assets['train_samples'],
               'source_manifest_file': assets['train_source_manifest'], 'rows': spec['training_pool_rows'],
               'output': root + '/pools/rq2'}, [inputs])
    probe = add('judges', 'probe-judges', {'output': root + '/api-probe/rq2'}, [inputs])
    h = {**H, 'path': assets['H_model_path']}
    h_receipt = assets['H_model_receipt']

    def generation(label, model, model_receipt, samples, split, tasks, deps=(), cache=None,
                   eligibility=None, panel_size=None, reuse=None, completed=False):
        directory = root + '/evaluations/' + label
        job = {'samples_file': samples, 'model': model, 'split': split,
               'tasks': tasks, 'target': label, 'deadline_unix': assets['deadline_unix'],
               'output': directory, 'reuse_generation_files': (reuse or {}).get('generations', [])}
        if (reuse or {}).get('public_h_reuse'):job['public_h_reuse']=reuse['public_h_reuse']
        if cache:
            job['conditioning_prompt']=spec['conditioning_prompt']
            job.update(cache_file=root + '/caches/' + cache + '.json',
                       expected_cache=ref(cache, 'expected_cache'))
        if eligibility:
            job['eligibility_file'] = eligibility
        if panel_size:
            job['panel_size'] = panel_size
        if completed:
            job['completed_endpoint_reuse']=True
        prepare = add(label + '-prepare', 'prepare-eval', job, deps)
        if completed:
            return prepare, prepare, directory
        submit = add(label + '-submit', 'submit', {'directory': directory, 'model_receipt': model_receipt,
                     'allow_complete_cache': True}, [prepare])
        collect = add(label + '-collect', 'collect', {'directory': directory, 'allow_complete_cache': True}, [submit])
        return prepare, collect, directory

    def cache(label, model, model_receipt, samples, split, deps=(), reuse=None):
        prepare, collect, directory = generation(label + '-states', model, model_receipt,
                                                 samples, split, list(STATES), deps, reuse=reuse)
        result = add(label, 'build-cache', {'samples_file': samples, 'requests_file': directory + '/generation_requests.jsonl',
                     'generations_file': directory + '/generations.jsonl', 'manifest_file': directory + '/manifest.json',
                     'split': split, 'predictor': model if isinstance(model, dict) and '$ref' in model else {k:v for k,v in model.items() if k != 'path'},
                     'expected_protocol': ref(prepare, 'cache_protocol'), 'require_complete': True,
                     'output': root + '/caches/' + label + '.json'}, [collect])
        return result, directory

    hv, hv_dir = cache('h-val', h, h_receipt, assets['validation_samples'], 'validation', [inputs],
                       assets.get('reuse', {}).get('H_validation'))
    ht, _ = cache('h-train', h, h_receipt, root + '/pools/rq2/samples.json', 'train', [pool])
    panel = root + '/panels/abcn-validation.json'
    panel_node = add('abcn-panel', 'prepare-eval-eligibility', {'samples_file': assets['validation_samples'],
                     'cache_file': root + '/caches/h-val.json', 'expected_cache': ref(hv, 'expected_cache'),
                     'split': 'validation', 'target': 'abcn-panel', 'model': h, 'output': panel}, [hv])
    train_panel = root + '/panels/cn-train.json'
    cn_elig = add('cn-eligibility', 'prepare-eligibility', {'samples_file': root + '/pools/rq2/samples.json',
                  'cache_file': root + '/caches/h-train.json', 'expected_cache': ref(ht, 'expected_cache'),
                  'model_path': h['path'], 'output': train_panel}, [ht])

    score_nodes = {}; score_paths = {}
    def response_eval(label, model, model_receipt, deps=(), conditioning=None, eligibility=panel, size=500, reuse=None):
        completed_source=assets.get('completed_AB',{}).get(label)
        if completed_source:
            reuse={'public_h_reuse':{'source_directory':completed_source}}
        prep, collected, directory = generation(label, model, model_receipt, assets['validation_samples'],
                                                'validation', ['response'], deps, cache=conditioning,
                                                eligibility=eligibility, panel_size=size, reuse=reuse,completed=bool(completed_source))
        if completed_source:
            score_job={'directory':directory,'source_directory':completed_source}
            if label in assets.get('completed_AB_scores_sha256',{}):
                score_job['source_scores_sha256']=assets['completed_AB_scores_sha256'][label]
            score=add(label+'-score','reuse-completed-endpoint',score_job,[prep])
        else:
            score = add(label + '-score', 'score', {'directory': directory,
                    'reuse_score_files': (reuse or {}).get('scores', [])}, [collected])
        score_nodes[label] = score; score_paths[label] = directory + '/scores.jsonl'
        return score
    response_eval('A', h, h_receipt, [panel_node], reuse=assets.get('reuse', {}).get('H_validation'))
    response_eval('B', h, h_receipt, [panel_node], conditioning=hv)

    def training(condition, deps, eligibility, conditioning=None, evaluation_panel=None):
        conf = preset(condition, 'rq2-' + condition.lower() + '-ossm-v1'); conf['resources']['storage_root'] = root
        slot = profile['slots'][profile['assignments'][condition]]
        conf['resources']['gpu_ids'] = slot['gpu_ids']
        model, receipt = h, h_receipt
        data = root + '/data/' + condition.lower()
        prep_job = {'samples_file': root + '/pools/rq2/samples.json',
                    'source_manifest_file': root + '/pools/rq2/source_manifest.json',
                    'validation_samples_file': assets['validation_samples'],
                    'validation_eligibility_file': evaluation_panel or panel, 'validation_size': 100,
                    'active_tasks': conf['science']['active_tasks'], 'conditioning': bool(conditioning),
                    'eligibility_file': eligibility, 'output': data}
        deps = [*deps, panel_node]
        if conditioning:
            prep_job.update(cache_file=root + '/caches/' + conditioning + '.json',
                            validation_cache_file=root + '/caches/' + 'h-val' + '.json',
                            expected_cache=ref(conditioning, 'expected_cache'))
            # Train and validation state protocol identities differ by split.
            prep_job['expected_validation_cache'] = ref('h-val' if condition == 'C' else 'ds-val', 'expected_cache')
        prepared = add(condition.lower() + '-data', 'prepare-training', prep_job, deps)
        bindings = {k:v for k,v in slot.items() if k != 'gpu_ids'}
        bindings.update(project_root=project, runtime_root=assets['runtime_root'], model_path=model['path'],
                        train_file=data + '/train.parquet', val_file=data + '/validation100.parquet', validation_size=100)
        from .research_runtime import compile_launch
        compile_launch(conf, bindings)  # Validate resource arithmetic and paths, without launching.
        freezes = root + '/frozen/' + condition.lower()
        frozen = add(condition.lower() + '-freeze', 'freeze-training', {'config': conf, 'bindings': bindings,
                      'training_manifest': data + '/manifest.json', 'checkpoints': spec['checkpoints'][condition],
                      'output': freezes, **({'cache_file': prep_job['cache_file']} if conditioning else {})}, [prepared])
        first = spec['checkpoints'][condition][0]
        preflight = add(condition.lower() + '-preflight', 'preflight', {
                        'config_file': ref(frozen, 'config_files/' + str(first)), 'bindings_file': ref(frozen, 'bindings_file'),
                        'model_receipt': receipt, 'training_manifest': data + '/manifest.json',
                        'judge_probe_receipt': root + '/api-probe/rq2/probe_receipt.json',
                        'output': root + '/runs/' + conf['run_id'] + '/preflight.json'}, [frozen, probe], gpu_ids=slot['gpu_ids'])
        previous = preflight; previous_step = None; export_barrier = None
        for step in spec['checkpoints'][condition]:
            job = {'config_file': ref(frozen, 'config_files/' + str(step)), 'bindings_file': ref(frozen, 'bindings_file'),
                   'asset_receipt': root + '/runs/' + conf['run_id'] + '/preflight.json'}
            if previous_step is not None:
                job.update(resume=root + '/runs/' + conf['run_id'] + '/global_step_' + str(previous_step),
                           resume_receipt=assets['workflow_root'] + '/receipts/' + previous + '.result.json')
            trained = add(condition.lower() + '-train-' + str(step), 'train', job, [previous]+([export_barrier] if export_barrier else []),
                          expect={'/step': step}, gpu_ids=slot['gpu_ids'])
            if step in spec['export_steps'][condition]:
                exported = add(condition.lower() + '-export-' + str(step), 'export', {
                    'config_file': ref(frozen, 'config_files/' + str(step)), 'bindings_file': ref(frozen, 'bindings_file'),
                    'step': step, 'output': root + '/runs/' + conf['run_id'] + '/export_step_' + str(step)}, [trained],
                    expect={'/parameter_delta_probe/status': 'passed'})
                export_barrier=exported  # Export before a later invocation can prune this checkpoint.
                if condition in ('C', 'N') and step in spec['evaluation_steps'][condition]:
                    label = condition + str(step)
                    response_eval(label, ref(exported, 'model'),
                                  root + '/runs/' + conf['run_id'] + '/export_verification_step_' + str(step) + '.json',
                                  [exported], conditioning=conditioning and 'h-val',
                                  eligibility=evaluation_panel or panel, size=500 if step == conf['science']['horizon'] else 100)
            previous = trained; previous_step = step
        return exported, conf

    training('C', [cn_elig, panel_node], train_panel, ht)
    training('N', [cn_elig, panel_node], train_panel)
    comparisons = [['B', 'A'], ['C50', 'B'], ['C50', 'N50'], ['N50', 'A']]
    add('abcn-analysis', 'analyze-pairs', {'samples_file': assets['validation_samples'],
         'scores': {k:score_paths[k] for k in ('A', 'B', 'C50', 'N50')},
         'comparisons': comparisons, 'family': 'ABCN_four_prespecified_comparisons',
         'output': root + '/analyses/abcn.json'}, [score_nodes[k] for k in ('A', 'B', 'C50', 'N50')])
    execution_scope=spec.get('conditions_scope','ABCN')
    if execution_scope not in ('A','AB','ABCN'):raise ValueError('Unknown condition scope')
    if execution_scope=='A':
        selected={n['id']:n for n in nodes}
        ap=selected['A-prepare'];ap['depends_on']=['inputs'];ap['job'].pop('eligibility_file',None)
        if not assets.get('completed_AB',{}).get('A'):ap['job']['cache_only']=True
        final=selected['A-score'];final.update(id='A-reuse',paid=False,depends_on=['A-prepare'])
        if not assets.get('completed_AB',{}).get('A'):final['command']='verify-reused-scores'
        selected['inputs']['job']['required_models']=[]
        nodes=[selected['inputs'],ap,final]
    if execution_scope=='AB':
        if not assets.get('completed_AB',{}).get('A'):
            ap=next(n for n in nodes if n['id']=='A-prepare');ap['job']['cache_only']=True
            score=next(n for n in nodes if n['id']=='A-score');score.update(command='verify-reused-scores',paid=False,depends_on=['A-prepare'])
        end=add('ab-analysis','analyze-pairs',{'samples_file':assets['validation_samples'],
            'scores':{k:score_paths[k] for k in ('A','B')},'comparisons':[['B','A']],
            'family':'AB_prespecified_R_primary_S_exploratory','output':root+'/analyses/ab.json'},
            [score_nodes[k] for k in ('A','B')])
        by_id={n['id']:n for n in nodes};keep=set()
        def include(name):
            if name in keep:return
            keep.add(name)
            for dep in by_id[name]['depends_on']:include(dep)
        include(end);nodes=[n for n in nodes if n['id'] in keep]
        for node in nodes:
            if node['id']=='inputs':node['job']['required_models']=['H']
        if any(n['command'] in ('train','preflight','export','select-pool') for n in nodes):
            raise ValueError('AB-only graph contains training work')
    plan = {'schema': 1, 'workflow_id': spec['workflow_id'], 'workflow_root': assets['workflow_root'],
            'spec': spec, 'assets': assets, 'profile': profile, 'nodes': nodes,
            'paid_execution_authorized': False, 'independent_of_P0_and_Jfix': True,
            'external_inputs': ['restored pinned sources/environment, identity maps, train half subset, historical validation500',
                                'verified Q/H model receipts', 'new stage budget/deadline authorization'],
            'compiler': 'humanlm_project.research_workflow/v1',
            'source_manifest':source_manifest(Path(__file__).resolve().parents[2]),
            'source_pins':{'recipe':'6a7dbd3f143fc0a9af599ed7a458fc503341f846',
                           'verl':'32705dc135c9a4a06f359361b3d394610ad07e0c'}}
    validate_graph(plan)
    return plan


def write_bundle(plan, destination):
    out = Path(destination)
    if out.exists():
        raise FileExistsError('Use a new source-only workflow bundle directory')
    write_json(out / 'workflow.json', plan)
    for node in plan['nodes']:
        write_json(out / 'jobs' / (node['id'] + '.template.json'), node['job'])
    write_json(out / 'bundle_receipt.json', {'workflow_sha256': digest(plan),
               'nodes': len(plan['nodes']), 'paid_calls': 0, 'contains_data_or_weights': False})
    return {'bundle': str(out), 'nodes': len(plan['nodes']), 'workflow_sha256': digest(plan), 'paid_calls': 0}


def completed(plan, folder, node_id, _memo=None):
    _memo = {} if _memo is None else _memo
    if node_id in _memo:
        return _memo[node_id]
    node = next(n for n in plan['nodes'] if n['id'] == node_id)
    path = Path(folder) / 'receipts' / (node_id + '.json')
    if not path.exists():
        _memo[node_id] = None
        return None
    receipt = read_json(path)
    if (receipt['workflow_sha256'] != digest(plan) or receipt['node_sha256'] != digest(node)
        or receipt['status'] != 'complete'):
        raise ValueError('Stale or incomplete workflow receipt')
    result = read_json(Path(folder) / 'receipts' / (node_id + '.result.json'))
    for name,expected in receipt.get('artifact_sha256',{}).items():
        path=Path(name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError('Frozen handoff artifact changed: '+name)
    if digest(result) != receipt['result_sha256']:
        raise ValueError('Workflow result was changed')
    parents={d:completed(plan,folder,d,_memo) for d in node['depends_on']}
    if any(v is None for v in parents.values()) or receipt['dependencies']!={d:digest(v) for d,v in parents.items()}:
        raise ValueError('Parent handoff identity changed')
    _memo[node_id]={**receipt,'result':result}
    return _memo[node_id]


def materialize(plan, folder, node):
    for dep in node['depends_on']:
        if completed(plan, folder, dep) is None:
            raise ValueError('Unfinished dependency: ' + dep)
    def resolve(value):
        if isinstance(value, dict) and set(value) == {'$ref'}:
            name, ptr = value['$ref'].split('#', 1)
            receipt = completed(plan, folder, name)
            if receipt is None:
                raise ValueError('Unfinished referenced artifact: ' + name)
            return copy.deepcopy(pointer(receipt, ptr))
        if isinstance(value, dict):
            return {k:resolve(v) for k,v in value.items()}
        if isinstance(value, list):
            return [resolve(v) for v in value]
        return value
    return resolve(node['job'])


def status(plan, folder):
    memo={}
    done = {n['id'] for n in plan['nodes'] if completed(plan, folder, n['id'],memo)}
    return {'complete': sorted(done), 'ready': [n['id'] for n in plan['nodes']
            if n['id'] not in done and set(n['depends_on']) <= done],
            'remaining': len(plan['nodes']) - len(done), 'paid_calls': 0}


def run_node(plan, folder, node_id, authorization=None, executor=None):
    from .research_execution import pod_only
    folder = Path(folder).resolve()
    pod_only(plan['assets']['project_root'])
    if str(folder) != plan['workflow_root'] or not folder.is_relative_to('/workspace'):
        raise ValueError('Execute from the exact Pod workflow root; never local storage')
    validate_graph(plan)
    if digest(read_json(Path(plan['assets']['project_root']) / 'configs/training_judges.json')) != plan['spec']['judges_sha256']:
        raise ValueError('Judge configuration changed since compilation')
    if plan.get('source_manifest') and source_manifest(plan['assets']['project_root'])!=plan['source_manifest']:
        raise ValueError('Executable source changed since workflow compilation')
    node = next(n for n in plan['nodes'] if n['id'] == node_id)
    if node_id.startswith(('d-s-','ds-','D0','d-r-','D-R')) and plan['spec'].get('D_design_status')=='pending_user_confirmation':
        raise PermissionError('D architecture and horizons need user confirmation; shared prompt approval does not approve D experiments')
    if node_id.startswith(('B-','c-','C','D0','d-r-','D-R')) and plan['spec'].get('conditioning_prompt_status')=='pending_user_review':
        raise PermissionError('B/C conditioning prompt must be discussed and explicitly versioned before execution')
    if node['paid'] and authorization is None:
        raise PermissionError('Matching new stage authorization required')
    with ExitStack() as stack:
        for name in ['node-' + node_id, *['gpu-' + str(g) for g in sorted(node['gpu_ids'])]]:
            lock_root = folder / 'locks' if name.startswith('node-') else Path(plan['assets']['storage_root']) / 'shared/locks'
            lock_root.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context((lock_root / (name + '.lock')).open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = completed(plan, folder, node_id)
        if prior:
            return {'state': 'complete_cached', 'node': node_id}
        job = materialize(plan, folder, node)
        if node['command']=='prepare-eval' and job.get('deadline_unix') is None and not job.get('cache_only') and not job.get('completed_endpoint_reuse'):
            if authorization is None:
                raise PermissionError('Bind the current authorized stage deadline before freezing evaluation requests')
            job['deadline_unix']=authorization['deadline_unix']
        write_json(folder / 'jobs-resolved' / (node_id + '.json'), job)
        if executor is None:
            from .research_jobs import dispatch
            executor = dispatch
        started = time.time()
        result = executor(node['command'], job, authorization)
        write_json(folder / 'receipts' / (node_id + '.result.json'), result)
        if result.get('state') == 'pending':
            return {'state': 'pending', 'node': node_id}
        for ptr, value in node['expect'].items():
            if pointer(result, ptr) != value:
                raise RuntimeError('Stage stopped before target or failed handoff evidence: ' + ptr)
        artifacts=[]
        if node['command']=='freeze-training':
            artifacts=[*result['config_files'].values(),result['bindings_file']]
        elif node['command']=='build-cache':
            artifacts=[result['cache_file']]
        elif node['command']=='select-pool':
            artifacts=[result['samples_file'],result['source_manifest_file']]
        artifact_hashes={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in artifacts}
        receipt = {'status': 'complete', 'artifact_sha256':artifact_hashes, 'workflow_sha256': digest(plan), 'node_sha256': digest(node),
                   'resolved_job_sha256': digest(job), 'result_sha256': digest(result),
                   'dependencies': {d:digest(completed(plan, folder, d)) for d in node['depends_on']},
                   'started_unix': started, 'finished_unix': time.time()}
        write_json(folder / 'receipts' / (node_id + '.json'), receipt)
    return {'state': 'complete', 'node': node_id}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['compile', 'status', 'run', 'advance'])
    parser.add_argument('--spec'); parser.add_argument('--assets'); parser.add_argument('--profile')
    parser.add_argument('--output'); parser.add_argument('--bundle'); parser.add_argument('--node')
    parser.add_argument('--authorization'); parser.add_argument('--execute', action='store_true')
    parser.add_argument('--max-nodes', type=int, default=1)
    args = parser.parse_args()
    if args.command == 'compile':
        if not all((args.spec, args.assets, args.profile, args.output)):
            parser.error('compile requires --spec --assets --profile --output')
        assets = read_json(args.assets)
        project = Path(__file__).resolve().parents[2]
        result = write_bundle(compile_workflow(read_json(args.spec), assets, read_json(args.profile),
                              read_json(project / 'configs/training_judges.json')), args.output)
    else:
        if not args.bundle:
            parser.error('--bundle required')
        folder = Path(args.bundle); plan = read_json(folder / 'workflow.json'); validate_graph(plan)
        if args.command == 'status' or not args.execute:
            result = {'execute': False, **status(plan, folder)}
        elif args.command == 'run':
            if not args.node:
                parser.error('run requires --node')
            result = run_node(plan, folder, args.node, read_json(args.authorization) if args.authorization else None)
        else:
            if not 1 <= args.max_nodes <= len(plan['nodes']):
                parser.error('Explicit bounded --max-nodes required')
            result = []
            for _ in range(args.max_nodes):
                ready = status(plan, folder)['ready']
                if not ready:
                    break
                item = run_node(plan, folder, ready[0], read_json(args.authorization) if args.authorization else None)
                result.append(item)
                if item['state'] == 'pending':
                    break
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
