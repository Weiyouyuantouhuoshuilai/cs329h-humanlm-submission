"""Prepare and merge the RQ3 responder inputs on a RunPod host."""
import argparse
import os
from pathlib import Path

from humanlm_project.io import digest, read_json, read_jsonl, write_json
from humanlm_project.research_execution import pod_only
from humanlm_project.research_jobs import prepare_eval, prepare_eligibility, prepare_training
from humanlm_project.research_handoffs import freeze_training
from humanlm_project.rq3.jobs import training_plan
from humanlm_project.rq3.cache import merge, partial_cache
from humanlm_project.rq3.config import GROUPS

ROOT = Path('/workspace/cs329h-rq3')
STAGE = Path('/workspace/humanlm-cache/research/e-core200-v3')
WORK = STAGE/'responder-preparation'
SHARDS = 4
POOL_SIZE = 8192
TRAIN_MINIMUM = 6400

def prepare_expert(expert, deadline):
    """Prepare one frozen expert's state-generation shards for its three routed dimensions."""
    pod_only(ROOT)
    run = STAGE/'runs'/f'rq3-{expert.lower()}-q0-core200-v3'
    receipt = read_json(run/'export_verification_step_200.json')
    if receipt.get('status') != 'passed' or receipt['model'].get('step') != 200:
        raise ValueError(f'{expert} final model export required')
    model = {**receipt['model'], 'path': str(run/'export_step_200')}
    pool = read_json(WORK/'train-pool8192/samples.json')
    if len(pool) != POOL_SIZE or digest(pool) != read_json(WORK/'train-pool8192/source_manifest.json')['samples_sha256']:
        raise ValueError('Frozen responder pool changed')
    for i in range(SHARDS):
        tag = f'{expert}_200_responder_train_{i}'
        out = WORK/'train-generations'/tag
        shard = WORK/'inputs'/f'{expert}-{i}.json'
        size = POOL_SIZE // SHARDS
        block = pool[i*size:(i+1)*size]
        write_json(shard,block)
        job = {'project_root':str(ROOT),'identity_manifest':'/workspace/research-recovered/data/identity/manifest.json',
               'identity_fix':False,'recipe':str(ROOT/'external/humanlm/humanlm'),
               'output':str(out),'target':tag,'samples_file':str(shard),
               'model':model,'tasks':list(GROUPS[expert]),'split':'train','deadline_unix':deadline}
        if not (out/'manifest.json').exists():
            prepare_eval(job)
        write_json(WORK/'generation-jobs'/f'{tag}.json',
                   {**job,'directory':str(out),'model_receipt':str(run/'export_verification_step_200.json')})
    print(expert,'prepared',SHARDS,'train-only Modal manifests; no paid calls',flush=True)

def load_partial(path, tasks):
    return partial_cache(read_json(path/'samples.json'), read_json(path/'manifest.json'),
                         read_jsonl(path/'generation_requests.jsonl'), read_jsonl(path/'generations.jsonl'), tasks)

def concat(parts):
    first = parts[0]
    result = {**first,'sample_ids':[],'records':{},'failures':[]}
    result.pop('sha256')
    for part in parts:
        for field in ('split','tasks','predictor','protocol'):
            if part[field]!=first[field]:
                raise ValueError(f'Inconsistent train shards: {field}')
        if set(result['sample_ids']) & part['records'].keys():
            raise ValueError('Train shards overlap')
        result['sample_ids'].extend(part['sample_ids'])
        result['records'].update(part['records'])
        result['failures'].extend(part['failures'])
    result['sha256'] = digest(result)
    return result

def freeze_cache():
    """Assemble both experts' saved outputs into the six-state caches for the responder."""
    pod_only(ROOT)
    for split in ('train','validation'):
        inputs={}
        for expert,tasks in GROUPS.items():
            if split=='train':
                inputs[expert]=concat([load_partial(WORK/'train-generations'/f'{expert}_200_responder_train_{i}',tasks)
                                       for i in range(SHARDS)])
            else:
                inputs[expert]=load_partial(STAGE/'endpoints'/expert.lower()/'evaluations'/f'{expert}_200',tasks)
        bundle=merge(inputs)
        write_json(WORK/'cache'/f'{split}.json',bundle['records'])
        write_json(WORK/'cache'/f'{split}.meta.json',{k:v for k,v in bundle.items() if k!='records'})
        print(split,bundle['coverage']['complete'],'complete expert state bundles',flush=True)

def bind_training():
    """Filter the completed cached inputs against the token limit and bind the responder's data files."""
    pod_only(ROOT)
    old_assets = read_json(STAGE/'bundle/plan.json')['assets']
    config = read_json(WORK/'config-proposed.json')
    train_cache_path = WORK/'cache/train.json'
    val_cache_path = WORK/'cache/validation.json'
    train_cache = read_json(train_cache_path)
    val_cache = read_json(val_cache_path)
    train_meta = read_json(WORK/'cache/train.meta.json')
    val_meta = read_json(WORK/'cache/validation.meta.json')
    if len(val_cache) != 500 or val_meta['coverage']['requested'] != 500:
        raise ValueError('Full fixed-500 cache is required; audit missing state outputs first')
    source = WORK/'train-pool8192'
    original = read_json(source/'samples.json')
    rows = [row for row in original if row['sample_id'] in train_cache]
    if len(rows) < TRAIN_MINIMUM:
        raise ValueError('Need 6400 complete training bundles for 200 steps')
    subset = WORK/'complete-train'
    write_json(subset/'samples.json',rows)
    write_json(subset/'source_manifest.json',
               {**read_json(source/'source_manifest.json'),'parent_samples_sha256':digest(original),
                'samples_sha256':digest(rows),'rows':len(rows),
                'sample_ids':[row['sample_id'] for row in rows]})
    eligibility = WORK/'train-eligibility.json'
    prep = {'project_root':str(ROOT),'identity_manifest':old_assets['identity_manifest'],
            'identity_fix':False,'recipe':old_assets['training_recipe'],
            'samples_file':str(subset/'samples.json'),'cache_file':str(train_cache_path),
            'expected_cache':train_meta['expected_cache'],'model_path':old_assets['model_path'],
            'output':str(eligibility)}
    if not eligibility.exists():
        prepare_eligibility(prep)
    eligible = read_json(eligibility)
    if len(eligible['sample_ids'])<TRAIN_MINIMUM:
        raise ValueError('Fewer than 6400 rows fit the existing token budget')
    bindings=read_json(STAGE/'bundle/plan.json')['runs'][1]['bindings']
    train_dir=WORK/'data'
    bindings.update(train_file=str(train_dir/'train.parquet'),val_file=str(train_dir/'validation500.parquet'))
    actual = {**old_assets,'recipe':old_assets['training_recipe'],
              'train_samples':str(subset/'samples.json'),'train_source_manifest':str(subset/'source_manifest.json'),
              'training_eligibility_file':str(eligibility),'train_cache_file':str(train_cache_path),
              'train_expected_cache':train_meta['expected_cache'],
              'validation_cache_file':str(val_cache_path),'validation_expected_cache':val_meta['expected_cache']}
    actual.pop('weekend_training_manifest',None)
    plan=training_plan(config,bindings,actual,continuous=True)
    for node in plan['nodes']:
        job=node['job']
        if node['command']=='prepare-training':
            if not (Path(job['output'])/'manifest.json').exists():prepare_training(job)
        elif node['command']=='freeze-training':
            if not (Path(job['output'])/'freeze_receipt.json').exists():freeze_training(job)
    write_json(WORK/'bound-training-plan.json',plan)
    print('RESPONDER_BOUND',len(eligible['sample_ids']),'eligible training rows; no paid calls',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    prep=sub.add_parser('prepare')
    prep.add_argument('--expert',choices=sorted(GROUPS),required=True)
    prep.add_argument('--deadline-unix',type=float,required=True)
    sub.add_parser('freeze-cache')
    sub.add_parser('bind-training')
    args=p.parse_args()
    if args.mode=='prepare':
        prepare_expert(args.expert,args.deadline_unix)
    elif args.mode=='freeze-cache':
        freeze_cache()
    else:
        bind_training()

if __name__=='__main__':
    main()
