"""Same-science J resume after the two-call DP synchronization correction."""
import pathlib,json,time,sys,subprocess,psutil
c=pathlib.Path('/workspace/jcn-closed-control');p=pathlib.Path('/workspace/cs329h-research-closed-dpsync-20261203')
sys.path[:0]=[str(p/'src'),str(p/'runtime')]
from humanlm_project.research_execution import source_fingerprint
from humanlm_project.io import digest
cfg=json.loads((c/'J-fix.json').read_text());run=pathlib.Path(cfg['resources']['storage_root'])/'runs'/cfg['run_id']
while psutil.pid_exists(459958):
 try:
  if psutil.Process(459958).status()==psutil.STATUS_ZOMBIE:break
 except psutil.NoSuchProcess:break
 if time.time()>json.loads((c/'stage.json').read_text())['deadline_unix']:raise RuntimeError('Stage deadline')
 time.sleep(2)
state=json.loads((c/'J-fix-state.json').read_text())
if state.get('phase')!='prefix_completed':raise RuntimeError('Original J did not save normally')
receipt=json.loads((run/'latest_recovery_receipt.json').read_text());old=json.loads((run/'research_run_identity.json').read_text());step=receipt['step']
if receipt['science_sha256']!=old['science_sha256'] or receipt['runtime_sha256']!=old['runtime_sha256'] or old['science_sha256']!=digest(cfg['science']):raise RuntimeError('Original checkpoint identity mismatch')
new={**old,'runtime_sha256':source_fingerprint(p,p/'runtime')}
proof={'unix_time':time.time(),'step':step,'from_identity':old,'to_identity':new,'runtime_patch':json.loads((c/'dp-sync-runtime-patch.json').read_text()),'checkpoint_created_under_original_runtime':True,'same_models_optimizer_RNG_dataloader':True,'source_checkpoint_receipt':str(run/'latest_recovery_receipt.json'),'no_checkpoint_bytes_rewritten':True}
(c/'J-runtime-handoff.json').write_text(json.dumps(proof,indent=2))
log=(c/('J-resume'+str(step)+'-dpsync.log')).open('a')
child=subprocess.Popen([sys.executable,str(c/'run-closed.py'),'J-fix','276',str(step)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(c/'J-dpsync-resume-process.json').write_text(json.dumps({'pid':child.pid,'resume_from':step,'unix_time':time.time()},indent=2));print('J_RESUME',child.pid,step,flush=True)
