"""Run the approved J0 responder after both E experts finish, without changing their stage."""
import argparse
import fcntl
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from prepare_e_responder import ROOT, STAGE, WORK, prepare_expert, freeze_cache, bind_training
from humanlm_project.conditioning_prompt import identity
from humanlm_project.io import digest, read_json, read_jsonl, write_json
from humanlm_project.research_jobs import prepare_eval_eligibility
from humanlm_project.research_runtime import compile_launch
from humanlm_project.rq3.analysis import compare_responses
from humanlm_project.protocol import STATES
from compare_e1_step25 import compare, score_maps, ZERO

CONTROL = WORK/'control'
ENDPOINTS = WORK/'endpoints'
TASKS = ['response']
STEPS = [0, 25, 75, 125, 175, 200]
RUN_ID = 'rq3-responder-q0-core-v3'

def wait_files(paths, deadline):
    while not all(p.is_file() for p in paths):
        if time.time() >= deadline:
            raise TimeoutError('A required responder artifact has not arrived by the deadline')
        time.sleep(5)

def wait_expert_uploads(deadline):
    paths = [STAGE/'endpoints'/expert/'evaluations'/f'{expert.upper()}_200/modal_call.json'
             for expert in ('e1', 'e2')]
    wait_files(paths, deadline)
    while not all(read_json(path).get('call_id') for path in paths):
        if time.time() >= deadline:
            raise TimeoutError('Expert endpoint weights did not finish uploading to Modal')
        time.sleep(5)


def call_job(command, path, stage):
    subprocess.run(job_args(command,path,stage), cwd=ROOT, check=True)

def job_args(command, path, stage):
    return [sys.executable, '-m', 'humanlm_project.research_jobs', command,
            '--job', str(path), '--authorization', str(stage), '--execute']

def freeze_stage(approval):
    stage = CONTROL/'stage.json'
    approved = read_json(approval)
    if approved.get('approved') is not True or approved.get('run_id') != RUN_ID:
        raise PermissionError('Responder authorization must cover this run')
    cap, hours = approved['cap_usd'], approved['hours']
    if not (0 < cap < float('inf') and 0 < hours < float('inf')):
        raise PermissionError('Responder approval needs finite positive budget and duration')
    start = time.time()
    stage_id = 'e_responder_q0_core_v3'
    if stage.exists():
        current=read_json(stage)
        if (current['stage_id'] != stage_id or current['total_cap_usd'] != cap
                or abs(current['deadline_unix']-current['started_unix']-3600*hours)>1
                or current['deadline_unix'] <= start
                or (STAGE/'runs'/RUN_ID/'active_invocation.json').exists()):
            raise ValueError('Existing stage does not support this pre-training recovery')
        return stage,current
    old = read_json(STAGE/'approved-stage.json')
    auth = {'schema':1,'scope':'humanlm-research-stage','stage_id':stage_id,'approved':True,
            'total_cap_usd':cap,'started_unix':start,'deadline_unix':start+3600*hours,
            'max_api_requests':65000,'pod_lease_excluded_from_cap':True,'storage_ceiling_usd':8,
            'ledger_path':str(STAGE/'shared'/f'{stage_id}_total_budget.json'),
            'rate_state_path':old['rate_state_path'],
            'evaluation_rate_state_path':old['evaluation_rate_state_path'],
            'modal_volume_name':old['modal_volume_name'],'evaluation_workers':64,'evaluation_rpm':600,
            'actions':{},'allowed_runs':[RUN_ID],'training_stop_ceiling_by_run':{RUN_ID:STEPS[-1]},
            'export_steps_by_run':{RUN_ID:STEPS[1:]}}
    write_json(stage,auth)
    return stage,auth

def responder_endpoint(step, config, bindings, stage, cache, eligible):
    from checkpoint_export_protection import protected_export
    from jcn_common import prepare_eval
    run = STAGE/'runs'/RUN_ID
    if step:
        path=run/f'export_verification_step_{step}.json'
        if not path.exists():
            protected_export(config,bindings,read_json(stage),step,run/f'export_step_{step}')
        receipt=read_json(path)
        model=receipt['model']
    else:
        receipt=read_json(STAGE/'bundle/plan.json')['assets']['model_receipt']
        receipt=read_json(receipt)
        model={**receipt['model'],'path':bindings['model_path']}
        if receipt['status'] != 'passed' or receipt['model_identity'] != digest(model):
            raise ValueError('Unverified J0 model receipt')
        # The generic Modal Qwen3 path may carry a different export file set.
        source=Path(bindings['model_path'])
        alias=source.with_name('Qwen3-8B-rq3-responder-j0-b968826')
        alias.mkdir(exist_ok=True)
        for filename in receipt['files']:
            origin=(source/filename).resolve(strict=True)
            if not origin.is_relative_to(source.resolve()):
                raise ValueError('Unexpected J0 weight path')
            target=alias/filename
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                os.link(origin,target)
        model={**model,'path':str(alias)}
        receipt={**receipt,'model':model,'model_identity':digest(model)}
    label=f'ERQ_{step}'
    response = prepare_eval(label,model,TASKS,cache=cache,eligibility=eligible)
    if not step:
        ensure_j0_state_reuse(model, response)
        return finish_panel(response, receipt)
    direct = prepare_eval(label+'_D',model,list(STATES),eligibility=eligible)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(finish_panel,response,receipt)
        upload = response/'modal_call.json'
        while not first.done() and not (upload.is_file() and read_json(upload).get('call_id')):
            time.sleep(5)
        if first.done():
            first.result()
        finish_panel(direct,receipt)
        first.result()


def ensure_j0_state_reuse(model, response):
    base = read_json(ZERO/'manifest.json')
    original = read_json(ZERO/'samples.json')
    subset = read_json(response/'samples.json')
    by_id = {row['sample_id']:row for row in original}
    current = read_json(response/'manifest.json')
    if base['protocol']['panel_sha256'] != digest(original) or any(by_id[row['sample_id']] != row for row in subset):
        raise ValueError('J0 baseline samples differ')
    protocol_keys = ('identity_protocol', 'r_config_sha256', 'r_template_sha256', 'native_parser_sha256')
    if (any(base[k] != current[k] for k in ('decoding','judges_sha256','judge_protocol'))
            or any(base['protocol'][k] != current['protocol'][k] for k in protocol_keys)):
        raise ValueError('J0 baseline decoding or Judge differs')
    if {k:v for k,v in base['model'].items() if k!='path'} != {k:v for k,v in model.items() if k!='path'}:
        raise ValueError('J0 baseline weights differ')


def finish_panel(directory, receipt):
    from jcn_common import generate
    generate(directory,receipt)
    if not (directory/'summary.json').exists():
        subprocess.run([sys.executable,str(ROOT/'scripts/jcn_common.py'),'score',str(directory)],
                       cwd=ROOT,check=True)

def length_summary(directory):
    by_task = {}
    for row in read_jsonl(directory/'generations.jsonl'):
        by_task.setdefault(row['task'], []).append(row)
    report = {}
    for task, rows in by_task.items():
        words = [len(r['parsed']['value'].split()) for r in rows if r.get('parsed', {}).get('value')]
        tokens = [r['output_tokens'] for r in rows if r.get('output_tokens') is not None]
        report[task] = {
            'requested': len(rows), 'valid_nonempty': len(words),
            'mean_words': mean(words) if words else None,
            'mean_tokens': mean(tokens) if tokens else None,
            'truncated': sum(r.get('finish_reason') == 'length' for r in rows),
        }
    return report


def analyze():
    p=ENDPOINTS/'evaluations'
    initial=p/'ERQ_0'
    samples=read_json(initial/'samples.json')
    sample_ids={s['sample_id'] for s in samples}
    results={}
    state_results={}
    reports={}
    initial_scores=read_jsonl(initial/'scores.jsonl')
    dimensions = ('D', *(f'D/{dim}' for dim in STATES))
    for step in STEPS:
        current=p/f'ERQ_{step}'
        if read_json(current/'samples.json') != samples:
            raise ValueError('Responder endpoint panel differs')
        rows=read_jsonl(current/'scores.jsonl')
        direct=p/f'ERQ_{step}_D' if step else ZERO
        if step and read_json(direct/'samples.json') != samples:
            raise ValueError('Responder direct-state panel differs')
        direct_rows=[r for r in read_jsonl(direct/'scores.jsonl')
                     if r['metric'].startswith('direct_') and r['sample_id'] in sample_ids]
        scored=score_maps(rows+direct_rows,'E1')
        keys=('R','S','D',*(f'{m}/{dim}' for m in ('S','D') for dim in STATES))
        reports[step]={
            'means': {k:{'mean':mean(scored[k].values()), 'n':len(scored[k])} for k in keys},
            'generation': {**length_summary(current), **{k:v for k,v in length_summary(direct).items() if k in STATES}},
            'R_S_source': str(current),'D_source':str(direct),'reused_J0_D':step==0,
        }
        if not step:
            baseline=scored
            continue
        results[step]=compare_responses(rows, initial_scores,samples)
        state_results[step]={k:compare(k,scored[k],baseline[k],samples) for k in dimensions}
    out=ENDPOINTS/'analysis'
    write_json(out/'endpoint_metrics_and_lengths.json',reports)
    write_json(out/'paired_D_vs_0.json',state_results)
    write_json(out/'paired_R_S_vs_0.json',results)


def run(approval):
    if not Path.cwd().is_relative_to('/workspace') or os.environ.get('HUMANLM_COMPUTE_BACKEND')!='runpod':
        raise RuntimeError('Execute this stage only from the RunPod workspace')
    CONTROL.mkdir(parents=True,exist_ok=True)
    with (CONTROL/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run_locked(approval)

def run_locked(approval):
    os.environ.update(HUMANLM_RESEARCH_PROJECT=str(ROOT),HUMANLM_RESEARCH_CONTROL=str(CONTROL),
                      HUMANLM_RESEARCH_DATA=str(ENDPOINTS))
    from jcn_common import setup, generate, update_auth
    from checkpoint_export_protection import pin_checkpoint
    setup()
    run_dirs=[STAGE/'runs'/f'rq3-{e}-q0-core200-v3' for e in ('e1','e2')]
    for r in run_dirs:
        if read_json(r/'latest_recovery_receipt.json')['step']!=200:
            raise ValueError('Both experts must finish 200 steps before the responder starts')
    expert_stage=read_json(STAGE/'approved-stage.json')
    wait_files([r/'export_verification_step_200.json' for r in run_dirs],expert_stage['deadline_unix'])
    wait_expert_uploads(expert_stage['deadline_unix'])
    stage,auth=freeze_stage(approval)
    deadline=auth['deadline_unix']
    job_files=sorted((WORK/'generation-jobs').glob('*.json'))
    if len(job_files)!=8:
        for expert in ('E1','E2'):
            prepare_expert(expert,deadline)
        job_files=sorted((WORK/'generation-jobs').glob('*.json'))
    jobs=[read_json(p) for p in job_files]
    if len(jobs)!=8:
        raise RuntimeError('Expected one frozen generation manifest per expert and shard')
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(generate,job['directory'],read_json(job['model_receipt'])) for job in jobs]
        for f in futures:f.result()
    wait_files([STAGE/'endpoints'/e/'evaluations'/f'{e.upper()}_200/generation_result.json'
                for e in ('e1','e2')],deadline)
    cached=[WORK/'cache'/f'{split}{suffix}' for split in ('train','validation')
            for suffix in ('.json','.meta.json')]
    if not all(path.is_file() for path in cached):
        freeze_cache()
    bind_training()
    plan=read_json(WORK/'bound-training-plan.json')
    preflight_node=next(n for n in plan['nodes'] if n['command']=='preflight')
    train_node=next(n for n in plan['nodes'] if n['command']=='train')
    config=read_json(train_node['job']['config_file'])
    bindings=read_json(train_node['job']['bindings_file'])
    spec=compile_launch(config,bindings)
    authorization=spec['authorization_identity']
    update_auth(lambda a:a['actions'].update({f'{kind}/{RUN_ID}':authorization
                                               for kind in ('preflight','train','export')}))
    assets=read_json(STAGE/'bundle/plan.json')['assets']
    val=Path(assets['validation_samples'])
    target=ENDPOINTS/'inputs/validation500/samples.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        os.link(val,target)
    cache={'cache_file':str(WORK/'cache/validation.json'),
           'expected_cache':read_json(WORK/'cache/validation.meta.json')['expected_cache'],
           'conditioning_prompt':identity()}
    eligible=WORK/'validation-eligibility.json'
    eligibility=prepare_eval_eligibility({'project_root':str(ROOT),'identity_fix':False,
        'identity_manifest':assets['identity_manifest'],'recipe':assets['evaluation_recipe'],'split':'validation',
        'target':'ERQ-common500','samples_file':str(val),'model':{**config['science']['initial_model'],'path':bindings['model_path']},
        'output':str(eligible),**cache})
    if eligibility['eligible'] != 500 or eligibility['total'] != 500:
        raise ValueError('The frozen 500-example panel has over-length prompts; preserve the eligibility receipt')
    preflight=CONTROL/'preflight.json'
    train=CONTROL/'train.json'
    write_json(preflight,preflight_node['job'])
    write_json(train,train_node['job'])
    call_job('preflight',preflight,stage)
    checkpoint_dir=STAGE/'runs'/RUN_ID
    observed={0}
    with (CONTROL/'train.log').open('ab') as log, ThreadPoolExecutor(max_workers=3) as pool:
        proc=subprocess.Popen(job_args('train',train,stage),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        evaluations={0:pool.submit(responder_endpoint,0,config,bindings,stage,cache,eligible)}
        while True:
            latest=checkpoint_dir/'latest_checkpointed_iteration.txt'
            last=int(latest.read_text()) if latest.is_file() else 0
            for step in STEPS[1:]:
                if step<=last and step not in observed:
                    pin_checkpoint(config,step,skip_if_exported=True)
                    evaluations[step]=pool.submit(responder_endpoint,step,config,bindings,stage,cache,eligible)
                    observed.add(step)
            if proc.poll() is not None:
                if proc.returncode:
                    raise RuntimeError('Responder training failed; inspect train.log')
                if last<STEPS[-1]:
                    raise RuntimeError('Responder stopped before the target update; latest state retained')
                break
            time.sleep(5)
        for future in evaluations.values():
            future.result()
    analyze()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--approval',type=Path,required=True)
    run(p.parse_args().approval)
