"""Bind and resume the existing E stage on the replacement eight-GPU Pod."""
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/workspace/cs329h-rq3')
BASE = Path('/workspace/humanlm-cache/research/e-core200-v3')
RESTORED = Path('/workspace/e-h100-migration-restore')
sys.path.insert(0, str(ROOT/'src'))
from humanlm_project.io import digest, read_json, write_json
from humanlm_project.research import Q
from humanlm_project.research_cloud import verify_model_export
from humanlm_project.research_execution import source_fingerprint
from humanlm_project.research_runtime import compile_launch
from humanlm_project.rq3.core200 import PANEL_SHA, verify_base

def main():
    if Path.cwd() != ROOT or os.environ.get('HUMANLM_COMPUTE_BACKEND') != 'runpod':
        raise RuntimeError('Use the configured replacement Pod')
    restored = read_json(RESTORED/'restore_receipt.json')
    if not restored['checkpoint_sha256_verified'] or not restored['metadata_sha256_verified']:
        raise ValueError('Incomplete Modal restore')
    archive = RESTORED/'metadata'
    marker = BASE/'a100_handoff_prepared.json'
    if marker.exists():
        raise FileExistsError('A100 stage already bound; inspect before re-launching')
    shutil.copytree(archive/'stage', BASE, dirs_exist_ok=True)
    shutil.copytree(archive/'restored-j-orig', '/workspace/restored-j-orig', dirs_exist_ok=True)
    auth = read_json(BASE/'approved-stage.json')
    if auth['total_cap_usd'] != 450 or not auth['pod_lease_excluded_from_cap'] or time.time()>=auth['deadline_unix']:
        raise ValueError('Original budget/deadline is unavailable or expired')
    ledger = read_json(auth['ledger_path'])
    if not ledger.get('entries'):
        raise ValueError('Existing stage ledger is missing')
    plan_path = BASE/'bundle/plan.json'
    plan = read_json(plan_path)
    e1,e2 = plan['runs']
    if e1['expert']!='E1' or e2['expert']!='E2':
        raise ValueError('Expected E1 continuation followed by fresh E2')
    assets = plan['assets']
    sample_file = Path(assets['validation_samples'])
    sample_file.parent.mkdir(parents=True,exist_ok=True)
    staged = Path(e1['data'])/'inputs/validation500/samples.json'
    if digest(read_json(staged)) != PANEL_SHA:
        raise ValueError('Restored historic panel differs')
    shutil.copy2(staged, sample_file)
    identity=Path(assets['identity_manifest'])
    if not identity.is_file():
        raise ValueError('Original identity manifest missing')
    from humanlm_project.identity import configure_manifest
    from humanlm_project.identity_mode import set_identity_fix
    configure_manifest(identity)
    set_identity_fix(False)
    verify_base(assets['base_eval_directory'], e1['config'], sample_file, assets['evaluation_recipe'])
    model_proof = read_json(assets['model_receipt'])
    if model_proof['model'] != Q:
        raise ValueError('Frozen original Q initialization differs')
    verify_model_export(assets['model_path'], model_proof)
    src = read_json(assets['train_source_manifest'])
    if digest(read_json(assets['train_samples'])) != src['samples_sha256']:
        raise ValueError('Frozen training row order differs')
    node = next(n for n in e1['training']['nodes'] if n['command']=='train')
    job = node['job']
    config = read_json(job['config_file'])
    bindings = read_json(job['bindings_file'])
    spec = compile_launch(config,bindings)
    r = BASE/'runs'/config['run_id']
    if config['execution']['stop_step'] != 200 or e2['config']['execution']['stop_step'] != 200:
        raise ValueError('Expected unchanged 200-step ceilings')
    native = restored['receipt']
    proof = {k:native[k] for k in ('step','world_size','science_sha256','runtime_sha256','files')}
    identity = {k:proof[k] for k in ('world_size','science_sha256','runtime_sha256')}
    if (proof['step']!=175 or proof['world_size']!=8 or identity!=read_json(r/'research_run_identity.json')
            or proof['science_sha256']!=spec['science_sha256']
            or proof['runtime_sha256']!=source_fingerprint(ROOT, bindings['runtime_root'])):
        raise ValueError('Same-run source identity differs; inspect the exact source before training')
    for key, expected in read_json(job['asset_receipt'])['data_files'].items():
        path = Path(bindings['train_file']).parent/key
        with path.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=expected['sha256']:
                raise ValueError(f'Frozen E1 parquet differs: {key}')
    # Keep the source trajectory for audit while the active step metrics resume
    # from the portable checkpoint. All original Judge calls stay in the ledger.
    import json
    for name in ('train_metrics.jsonl', 'task_metrics.jsonl', 'exposure_metrics.jsonl'):
        p = r/name
        if not p.exists():
            continue
        archived = r/(name+'.h100_source')
        if not archived.exists():
            shutil.copy2(p, archived)
        lines = archived.read_text().splitlines(keepends=True)
        p.write_text(''.join(line for line in lines if json.loads(line).get('global_step', 0) <= 175))
    checkpoint = r/'global_step_175'
    if not checkpoint.exists():
        Path(restored['checkpoint']).rename(checkpoint)
    resume_proof = r/'migration_resume175_receipt.json'
    write_json(resume_proof, proof)
    (r/'latest_checkpointed_iteration.txt').write_text('175')
    for name in ('latest_recovery_receipt.json','trainer_pid.json','active_invocation.json','STOP_AFTER_STEP'):
        p=r/name
        if p.exists():
            p.rename(r/(name+'.h100_source'))
    call = read_json(Path(e1['data'])/'evaluations/E1_175/modal_call.json')
    if call['call_id'] != restored['handoff']['evaluation_175_call']:
        raise ValueError('Lost in-flight Modal call')
    job.update(resume=str(checkpoint),resume_receipt=str(resume_proof))
    e1['training']['nodes'] = [node]
    patch = BASE/'bundle/a100-resume'
    patch.mkdir(exist_ok=True)
    write_json(patch/'plan.json',plan)
    write_json(marker,{'resume_step':175,'science_sha256':spec['science_sha256'],
                       'runtime_sha256':proof['runtime_sha256'],'modal175_call':call['call_id'],
                       'deadline_unix':auth['deadline_unix'],'cap':auth['total_cap_usd']})
    print('A100_RESUME_PREPARED', flush=True)

if __name__=='__main__':
    main()
