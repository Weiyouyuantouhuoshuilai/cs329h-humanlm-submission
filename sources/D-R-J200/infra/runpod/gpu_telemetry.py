"""Small Pod GPU -> W&B monitor, independent of trainer and Judge; no model loads."""
import csv, json, os, subprocess, time
from pathlib import Path
from humanlm_project.credentials import project_environment

def main():
    import wandb
    root=Path(os.environ.get('HUMANLM_PROJECT_ROOT','/workspace/cs329h-research-p0-deepinfra'))
    if not root.resolve().is_relative_to('/workspace'):
        raise RuntimeError('Run telemetry on Pod only')
    env=project_environment(root)
    os.environ.update({k:v for k,v in env.items() if k.startswith('WANDB_')})
    clock=json.loads(Path('/workspace/p0-control/budget-clock.json').read_text())
    run=wandb.init(entity=env['WANDB_ENTITY'],project=env.get('WANDB_PROJECT','cs329h-humanlm'),
                   id='p0-pod-gpu-20261202',name='P0 Pod: all 8 GPU utilization',resume='allow',
                   config={'scope':'GPU telemetry only; no Judge calls','interval_seconds':10},
                   settings=wandb.Settings(init_timeout=20))
    print('GPU_TELEMETRY_URL',run.url,flush=True)
    fields='index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw'
    try:
        while time.time()<clock['deadline_unix']:
            p=subprocess.run(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=8)
            metrics={'lease/elapsed_minutes':(time.time()-clock['started_unix'])/60}
            for row in csv.reader(p.stdout.splitlines()):
                if len(row)!=6:continue
                i=int(row[0]);u,mu,used,total,power=map(float,row[1:])
                for k,v in {'compute_util_pct':u,'memory_controller_util_pct':mu,'vram_used_GiB':used/1024,'vram_used_pct':100*used/total,'power_watts':power}.items():
                    metrics[f'gpu_{i}/{k}']=v
            run.log(metrics)
            time.sleep(10)
    finally:
        run.finish()

if __name__=='__main__':main()
