"""Start the prepared D-TAC state learner after the responder's native checkpoint."""
import argparse
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

from humanlm_project.io import read_json, write_json

PROJECT = Path('/workspace/cs329h-tac')
TAC = Path('/workspace/humanlm-cache/research/d-tac-20261204')
EXPERTS = Path('/workspace/humanlm-cache/research/e-core200-v3')
RESPONDER = EXPERTS/'runs/rq3-responder-q0-core-v3'
STEPS = [25, 75, 125, 175, 200]


def wait_for_responder():
    stage = EXPERTS/'responder-preparation/control/stage.json'
    receipt = RESPONDER/'latest_recovery_receipt.json'
    while not (receipt.is_file() and read_json(receipt)['step'] == 200):
        if stage.is_file() and time.time() >= read_json(stage)['deadline_unix']:
            raise TimeoutError('The responder did not reach its full 200-step checkpoint')
        time.sleep(15)


def run(approval):
    from humanlm_project.research_execution import pod_only
    pod_only(PROJECT)
    approved = read_json(approval)
    control = TAC/'launch'
    config = read_json(control/'config.json')
    plan = read_json(control/'launch.json')
    run_id = config['run_id']
    if approved.get('approved') is not True or approved['run_id'] != run_id:
        raise PermissionError('Explicit D-TAC budget and time authorization required')
    cap, hours = approved['cap_usd'], approved['hours']
    if not (0 < cap < float('inf') and 0 < hours < float('inf')):
        raise ValueError('D-TAC budget and duration must be finite and positive')
    with (control/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        wait_for_responder()
        stage_path = control/'stage.json'
        if stage_path.exists():
            raise FileExistsError('D-TAC stage has already started; preserve its ledger')
        shared = read_json(EXPERTS/'approved-stage.json')
        started = time.time()
        identity = plan['authorization_identity']
        stage = {
            'schema':1,'scope':'humanlm-research-stage','stage_id':'d_tac_200',
            'approved':True,'total_cap_usd':cap,'started_unix':started,
            'deadline_unix':started+3600*hours,'max_api_requests':40000,
            'pod_lease_excluded_from_cap':True,'storage_ceiling_usd':6,
            'ledger_path':str(Path(config['resources']['storage_root'])/'shared'/'d_tac_200_total_budget.json'),
            'rate_state_path':shared['rate_state_path'],
            'evaluation_rate_state_path':shared['evaluation_rate_state_path'],
            'modal_volume_name':shared['modal_volume_name'],'evaluation_workers':64,
            'evaluation_rpm':600,'actions':{f'{action}/{run_id}':identity for action in ('preflight','train','export')},
            'allowed_runs':[run_id],'training_stop_ceiling_by_run':{run_id:200},
            'export_steps_by_run':{run_id:STEPS},
        }
        credentials = PROJECT/'.env'
        if not credentials.exists():
            credentials.symlink_to('/workspace/cs329h-rq3/.env')
        write_json(stage_path,stage)
        env = {**os.environ,'PYTHONPATH':str(PROJECT/'src'),'HUMANLM_COMPUTE_BACKEND':'runpod'}
        entry = PROJECT/'research/experiments/rq4/tac/entry.py'
        with (control/'evaluation-watch.log').open('a') as log:
            watch = subprocess.Popen(
                [sys.executable,str(control/'watch_d_state_endpoints.py'),'--project',str(PROJECT),
                 '--control',str(control),'--data',str(TAC/'endpoints')],
                cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
            )
        subprocess.run([sys.executable,str(entry),'run','--directory',str(control),
                        '--authorization',str(stage_path)],cwd=PROJECT,env=env,check=True)
        if watch.wait() != 0:
            raise RuntimeError('D-TAC training finished with pending evaluation; inspect watcher log')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approval',type=Path,required=True)
    run(parser.parse_args().approval)
