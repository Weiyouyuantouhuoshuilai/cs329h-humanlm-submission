import fcntl,os,subprocess,sys,time
from pathlib import Path
from humanlm_project.io import read_json,write_json
from humanlm_project.research_execution import checkpoint_receipt
root=Path('/workspace/cs329h-rq3')
base=Path('/workspace/humanlm-cache/research/e-core200-v3')
control=base/'control/e2'
run=base/'runs/rq3-e2-q0-core200-v3'
stage=control/'stage.json'
proof=read_json(base/'e2-deadline-extension.json')
old,new=proof['old_deadline_unix'],proof['new_deadline_unix']
while time.time()<old-235:
 saved=run/'latest_recovery_receipt.json'
 if saved.is_file() and read_json(saved)['step']==200:
  sys.exit('E2 reached 200 on the original invocation; no restart')
 time.sleep(20)
lock=run/'trainer.writer.lock'
with lock.open('a') as f:
 while True:
  try:
   fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   break
  except BlockingIOError:
   if time.time()>=new-600:raise RuntimeError('Insufficient time for a safe restart')
   time.sleep(5)
 step=int((run/'latest_checkpointed_iteration.txt').read_text().strip())
 if step==200:sys.exit('E2 reached 200; no restart')
 if time.time()<old-240 or time.time()>=new-600:raise RuntimeError('Outside the approved handoff window')
 auth=read_json(stage)
 if auth['deadline_unix']!=new or auth['total_cap_usd']!=450:raise RuntimeError('Unrecognized E2 extension')
 saved=run/'latest_recovery_receipt.json'
 checkpoint=run/f'global_step_{step}'
 if not saved.is_file() or read_json(saved)['step']!=step:
  identity=read_json(run/'research_run_identity.json')
  write_json(saved,checkpoint_receipt(checkpoint,**identity))
 job=read_json(control/'train-200.job.json')
 job.update(resume=str(checkpoint),resume_receipt=str(saved))
 job_path=control/'train-deadline-resume.job.json'
 write_json(job_path,job)
 print(f'E2 continuing from fully saved step {step} on the original ledger',flush=True)
argv=[sys.executable,'-m','humanlm_project.research_jobs','train','--job',str(job_path),
      '--authorization',str(stage),'--execute']
subprocess.run(argv,cwd=root,check=True)
if read_json(run/'latest_recovery_receipt.json')['step']!=200:raise RuntimeError('E2 stopped before step 200')
print('E2 reached 200 on the extended invocation',flush=True)
