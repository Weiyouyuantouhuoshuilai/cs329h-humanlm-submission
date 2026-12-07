#!/usr/bin/env python3
"""Preserve this run's full step200 state on Pod; no GPU/Judge/HF calls."""
import argparse, hashlib, importlib.metadata, json, os, shutil, sys, tarfile, time
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',required=True)
    ap.add_argument('--control',required=True)
    a=ap.parse_args()
    project,control=Path(a.project).resolve(),Path(a.control).resolve()
    if any(not x.is_relative_to('/workspace') for x in (project,control)):
        raise ValueError('Checkpoint preservation runs only on Pod')
    sys.path[:0]=[str(project/'src')]
    from humanlm_project.io import read_json,write_json
    from humanlm_project.checkpoint_retention import checkpoint_files
    cfg=read_json(control/'J-orig.json')
    run=Path(cfg['resources']['storage_root'])/'runs'/cfg['run_id']
    dest=Path(cfg['resources']['storage_root'])/'archives'/(cfg['run_id']+'-step200-resume')
    dest.mkdir(parents=True,exist_ok=True)
    def status(phase,**fields):
        write_json(control/'checkpoint200-archive-status.json',
                   {'phase':phase,'updated_unix':time.time(),'destination':str(dest),**fields})
        print(phase,flush=True)
    status('waiting_for_committed_step200')
    source=run/'global_step_200'
    while True:
        auth=read_json(control/'stage.json')
        if time.time()>=auth['deadline_unix']:
            status('deadline_before_step200_preserved_existing_run');return
        latest=run/'latest_checkpointed_iteration.txt'
        if latest.exists() and int(latest.read_text())>=200 and all(
            p.is_file() and not p.is_symlink() and p.stat().st_size
            for p in checkpoint_files(source,8)):
            break
        time.sleep(5)
    target=dest/'global_step_200'
    if not target.exists():
        shutil.copytree(source,target,copy_function=os.link)
    required=checkpoint_files(target,8)
    if not all(p.is_file() and not p.is_symlink() and p.stat().st_size for p in required):
        raise RuntimeError('Incomplete full checkpoint; never mark as archived')
    status('full_checkpoint_hardlinked_waiting_for_native_receipt',
           required_files=len(required),hardlinks=True)
    while not (run/'latest_recovery_receipt.json').exists():
        if time.time()>=read_json(control/'stage.json')['deadline_unix']:
            status('full_checkpoint_preserved_native_receipt_pending');return
        time.sleep(5)
    receipt=read_json(run/'latest_recovery_receipt.json')
    if receipt['step']!=200:raise RuntimeError('Native recovery receipt is not step200')
    for name,meta in receipt['files'].items():
        p=target/name
        if not p.is_file() or p.stat().st_size!=meta['bytes']:
            raise RuntimeError('Native receipt file size mismatch')
    import torch
    for rank in range(8):
        extra=torch.load(target/'actor'/f'extra_state_world_size_8_rank_{rank}.pt',map_location='cpu',weights_only=False)
        if extra.get('lr_scheduler') is None or not extra.get('rng'):
            raise RuntimeError('Missing scheduler or RNG state')
    loader=torch.load(target/'data.pt',map_location='cpu',weights_only=False)
    if not loader:raise RuntimeError('Missing dataloader state')
    write_json(dest/'checkpoint_receipt.json',receipt)
    for name in ['research_run_identity.json','active_invocation.json','preflight.json',
                 'latest_recovery_receipt.json']:
        shutil.copy2(run/name,dest/name)
    shutil.copytree(control,dest/'control',dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('*.log','*.lock','__pycache__','.env',
                                                 '*.pid.json','checkpoint200-archive-status.json'))
    # Only the immutable data files named by the frozen binding.
    inv=read_json(run/'active_invocation.json')
    data=dest/'data';data.mkdir(exist_ok=True)
    for key in ('train_file','val_file'):
        p=Path(inv['bindings'][key]);q=data/p.name
        if not q.exists():os.link(p,q)
    dm=Path(inv['bindings']['train_file']).parent/'manifest.json'
    if dm.exists():shutil.copy2(dm,data/'manifest.json')
    assets=read_json(control/'actual-assets.json')
    panel=Path(assets['validation_samples'])
    if not (data/'validation500_samples.json').exists():os.link(panel,data/'validation500_samples.json')
    frozen=Path(cfg['resources']['storage_root'])/'frozen'/cfg['run_id']
    shutil.copytree(frozen,dest/'frozen',dirs_exist_ok=True)
    packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()
              if d.metadata.get('Name')}
    write_json(dest/'environment.json',{'python':sys.version,'packages':packages,
        'original_project':str(project),'original_run':str(run)})
    archive=dest/'actual-source-runtime.tar.gz'
    if not archive.exists():
        with tarfile.open(archive,'w:gz',compresslevel=1) as tf:
            for folder in ['src','runtime','evaluation','infra','scripts']:
                for p in sorted((project/folder).rglob('*')):
                    if not p.is_file() or p.is_symlink() or '__pycache__' in p.parts:
                        continue
                    if p.suffix not in ('.py','.sh','.json','.yaml','.yml','.jinja','.txt','.toml','.md'):
                        continue
                    tf.add(p,arcname=str(Path('project')/p.relative_to(project)),recursive=False)
            for p in [project/'pyproject.toml',project/'configs/training_judges.json']:
                if p.is_file():tf.add(p,arcname=str(Path('project')/p.relative_to(project)),recursive=False)
    manifest={}
    for p in dest.rglob('*'):
        if not p.is_file() or p.name=='archive_manifest.json':continue
        rel=str(p.relative_to(dest))
        if rel.startswith('global_step_200/'):
            meta=receipt['files'][str(p.relative_to(target))]
            sha=meta['sha256']
        else:
            with p.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
        manifest[rel]={'bytes':p.stat().st_size,'sha256':sha}
    write_json(dest/'archive_manifest.json',{'run_id':cfg['run_id'],'step':200,
        'world_size':8,'files':manifest,'weights_only':False,
        'contains_model_optimizer_scheduler_rng_dataloader':True,
        'hf_upload_status':'pending_capacity_and_upload_verification',
        'future_training_authorized':False})
    status('pod_full_resume_archive_ready',files=len(manifest),
           unique_payload_bytes=sum(x['bytes'] for x in manifest.values()),
           full_checkpoint_bytes=sum(x['bytes'] for x in receipt['files'].values()),
           hf_upload_complete=False)

if __name__=='__main__':main()
