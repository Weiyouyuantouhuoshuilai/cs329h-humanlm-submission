#!/usr/bin/env python3
"""Run beside training: one sequential CPU export worker, no dashboard/services."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.runpod_runtime import settings,export
from humanlm_project.io import read_json
from humanlm_project.checkpoint_retention import checkpoint_files,prune_training_states
p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');a=p.parse_args()
cfg,_,_=settings();out=Path('/workspace/humanlm-cache/runs')/cfg['run_id']
while True:
    marker=out/'latest_checkpointed_iteration.txt'
    latest=int(marker.read_text()) if marker.exists() else 0
    for step in cfg['comparison_steps']:
        proof=out/f'export_verification_step_{step}.json'
        if latest>=step and all(p.exists() for p in checkpoint_files(out/f'global_step_{step}',8)) and not (proof.exists() and read_json(proof).get('status')=='passed'):
            print(json.dumps(export(step)),flush=True)
    if latest:print(json.dumps(prune_training_states(out,8,cfg['comparison_steps'],keep=2)),flush=True)
    if not a.watch or latest>=276:break
    time.sleep(15)
