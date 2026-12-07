"""Only aggregate calibration metadata may be downloaded locally."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT))
from humanlm_project.io import read_json,write_json

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['start','resume','status','result','refresh','cancel']);p.add_argument('--execute',action='store_true');p.add_argument('--stage',choices=['base','qwen235','thinking'],default='base');a=p.parse_args()
 stem={'base':'open-judge-calibration','qwen235':'open-judge-qwen235','thinking':'open-judge-thinking'}[a.stage]
 spec=read_json(ROOT/('research/stages/'+stem+'-20261201.authorized.json'));receipt=ROOT/('artifacts/'+stem+'-run.json')
 summary_path=ROOT/('artifacts/'+stem+'-summary.json')
 if spec.get('execution_status')=='stopped_by_user' and (a.command=='refresh' or (a.command in ('start','resume') and a.execute)):raise PermissionError('Stopped by user; no paid resumption or analysis until scope is explicitly updated')
 if a.command in ('start','resume') and not a.execute:print(json.dumps(spec));return
 from humanlm_project.credentials import load_project_env
 values=load_project_env(ROOT,required=('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET','OPENROUTER_API_KEY') if a.command in ('start','resume') else ('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET'))
 import modal
 if a.command=='refresh':
  from infra.open_judge_modal import CalibrationBackend
  backend=CalibrationBackend(ROOT,values);backend.start()
  try:
   out=backend.analyze.remote(spec)
   write_json(summary_path,out)
   print(json.dumps({'state':'aggregate_refreshed','summary_file':str(summary_path.relative_to(ROOT)),'billing':out['billing']}))
  finally:backend.close()
  return
 if a.command in ('start','resume'):
  if not spec['approved'] or time.time()>=spec['deadline_unix']:raise PermissionError('Expired authorization')
  if receipt.exists():
   if a.command!='resume':raise PermissionError('Existing submission; use explicit resume after termination')
   previous=read_json(receipt)
   try:
    modal.FunctionCall.from_id(previous['call_id']).get(timeout=0)
   except TimeoutError:raise PermissionError('Prior call still active; stop and reconcile before resubmission')
   except Exception as e:
    if type(e).__name__ not in ('FunctionCancelledError','ExecutionError','RemoteError','BudgetExceeded'):raise
   write_json(ROOT/('artifacts/'+stem+'-previous-run.json'),previous)
  from infra.open_judge_modal import CalibrationBackend
  backend=CalibrationBackend(ROOT,values);backend.start()
  try:
   write_json(receipt,{'state':'submission_inflight','call_id':None})
   call=backend.execute.spawn(spec);record={'state':'submitted','call_id':call.object_id,'app_id':backend.app.app_id,'submitted_unix':time.time()};write_json(receipt,record);print(json.dumps(record))
  finally:backend.close()
  return
 record=read_json(receipt);volume=modal.Volume.from_name('cs329h-humanlm-training',create_if_missing=False,version=2)
 if a.command=='status':
  try:
   raw=b''.join(volume.read_file('/research/'+spec['stage_id']+'/status.json'))
   if len(raw)>65536:raise RuntimeError('Metadata too large')
   out=json.loads(raw);write_json(ROOT/('artifacts/'+stem+'-progress.json'),out);print(json.dumps(out,ensure_ascii=False,indent=2))
  except (FileNotFoundError,modal.exception.NotFoundError):print(json.dumps({'state':'starting','receipt':record}))
 elif a.command=='cancel':
  if a.execute:modal.FunctionCall.from_id(record['call_id']).cancel(terminate_containers=True)
  print(json.dumps({'cancelled':a.execute}));return
 else:
  try:out=modal.FunctionCall.from_id(record['call_id']).get(timeout=0)
  except TimeoutError:print(json.dumps({'state':'pending'}));return
  # A later aggregate-only refresh supersedes the immutable scorer return.
  try:
   raw=b''.join(volume.read_file('/research/'+spec['stage_id']+'/comparison.json'))
   if len(raw)>2*1024**2:raise RuntimeError('Unexpected large aggregate')
   refreshed=json.loads(raw)
   if refreshed.get('analysis_revision')=='open-judge-calibration-v2-matched-associations':out=refreshed
  except (FileNotFoundError,modal.exception.NotFoundError,json.JSONDecodeError,UnicodeDecodeError):pass
  target=summary_path
  if target.exists() and read_json(target).get('analysis_revision')=='open-judge-calibration-v2-matched-associations' and not out.get('analysis_revision'):out=read_json(target)
  write_json(target,out);print(json.dumps({'state':'completed','summary_file':str(summary_path.relative_to(ROOT)),'budget':out['budget']}))
if __name__=='__main__':main()
