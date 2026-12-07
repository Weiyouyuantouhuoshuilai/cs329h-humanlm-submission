import subprocess,sys,time,os
from pathlib import Path
from humanlm_project.io import read_json
root=Path('/workspace/cs329h-rq3')
base=Path('/workspace/humanlm-cache/research/e-core200-v3')
work=base/'responder-preparation'
e2=base/'runs/rq3-e2-q0-core200-v3/latest_recovery_receipt.json'
print('Waiting for the complete native E2 step-200 receipt. No responder reservation yet.',flush=True)
while time.time()<read_json(base/'approved-stage.json')['deadline_unix']:
 if e2.is_file() and read_json(e2)['step']==200:
  print('E2 complete; running approved responder handoff.',flush=True)
  subprocess.run([sys.executable,'-u',str(root/'scripts/run_e_responder.py'),'--approval',str(work/'approval.json')],cwd=root,check=True)
  break
 time.sleep(10)
else:raise TimeoutError('E2 did not finish within the expert stage')
