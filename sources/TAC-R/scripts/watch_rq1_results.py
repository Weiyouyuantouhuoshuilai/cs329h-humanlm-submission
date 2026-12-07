"""Lightweight progress/W&B reuse and final offline RQ1 analysis; no extra Judge calls."""
import datetime,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'evaluation')]
from humanlm_project.credentials import load_project_env
from humanlm_project.io import read_json,write_json,append_jsonl
from joint_runtime import read_jsonl
OUT=ROOT/'artifacts/rq1-direct-v1';BASE=ROOT/'artifacts/runpod-bootstrap';dest=OUT/'scoring'
score_pid=read_json(ROOT/'artifacts/runpod-migration/AGENT_STATE.json')['rq1_direct']['score_pid'];deadline=read_json(OUT/'protocol.json')['deadline_unix'];wb=None
try:
 load_project_env(ROOT);import wandb
 wb=wandb.init(entity=os.environ.get('WANDB_ENTITY','r92chen-tredence'),project=os.environ.get('WANDB_PROJECT','cs329h-humanlm'),id='rq1-direct-v1-opinion-20261128',resume='allow',name='RQ1 direct states - fixed500',group='opinion-joint-276-runpod-20261128',job_type='rq1_evaluation',dir=str(OUT),settings=wandb.Settings(init_timeout=30),config={'panel':500,'states':6,'checkpoints':[0,25,75,125,175,200,225,276],'judge':'claude-haiku-4-5-20251001','response_state_and_direct_state_are_separate':True,'api_cap_usd':150,'total_cap_usd':550})
 wb.define_metric('checkpoint_step');wb.define_metric('validation/direct_state_consistency/*',step_metric='checkpoint_step')
 write_json(OUT/'wandb_monitor.json',{'url':wb.url,'id':wb.id,'entity':wb.entity,'project':wb.project})
except Exception as exc:write_json(OUT/'wandb_fallback.json',{'error_type':type(exc).__name__,'fallback':'Pod JSONL logs remain authoritative; inference and scoring unaffected'})
def alive(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z'
 except FileNotFoundError:return False
try:
 while True:
  m=read_json(OUT/'monitor_latest.json');scores=read_jsonl(dest/'scores.jsonl');missing=read_jsonl(dest/'missing.jsonl');keys={(z['target'],z['sample_id'],z['task']) for z in scores+missing};cost=m['estimated_total_upper_usd']
  metrics=read_jsonl(dest/'judge_metrics.jsonl');api=sum(x['actual_usd'] for x in metrics)
  paper_scores=read_jsonl(BASE/'evaluations/paper_test/scores.anthropic.jsonl')
  state={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'generated':sum(x['records'] for x in m['targets']),'requested':24000,'scores_accepted':len(scores),'technical_or_exhausted_missing':len(missing),'judged_or_missing':len(keys),'rq1_api_actual_usd':api,'estimated_total_upper_usd':cost,'score_process_alive':alive(score_pid),'paper_score_records':len(paper_scores)}
  append_jsonl(OUT/'progress.jsonl',state);write_json(OUT/'progress_latest.json',state);print(json.dumps(state),flush=True)
  if wb:wb.log({'progress/generated':state['generated'],'progress/judged_or_missing':len(keys),'progress/paper_score_records':len(paper_scores),'cost/rq1_api_actual_usd':api,'cost/estimated_total_upper_usd':cost})
  if len(keys)==24000 and state['generated']==24000 and not state['score_process_alive']:
   existing_complete=read_json(dest/'complete.json') if (dest/'complete.json').exists() else {}
   write_json(dest/'complete.json',{'complete':True,'accepted_scores':len(scores),'missing':len(missing),'total':24000,'new_api_calls_for_analysis':0,'completed_utc':existing_complete.get('completed_utc',state['utc']),'reconciled_utc':state['utc']})
   result=subprocess.run([sys.executable,'analysis/report_rq1.py'],cwd=ROOT,capture_output=True,text=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'2','OMP_NUM_THREADS':'2'})
   write_json(OUT/'final_analysis_execution.json',{'returncode':result.returncode,'stdout':result.stdout[-3000:],'stderr':result.stderr[-3000:]})
   if result.returncode==0 and wb:
    report=read_json(ROOT/'analysis/output/runpod/rq1/rq1_results.json')
    for step in [0,25,75,125,175,200,225,276]:
     target='base' if step==0 else f'checkpoint_{step}';values={'checkpoint_step':step}
     for row in report['trajectory']:
      if row['target']==target and row['metric'].startswith('C_') and row['mean'] is not None:values['validation/direct_state_consistency/'+row['metric'][2:]]=row['mean'];values['coverage/direct_state_consistency/'+row['metric'][2:]]=row['count']
     wb.log(values)
   p=ROOT/'STATUS.md';p.write_text(p.read_text()+'\n\nRQ1 direct-state scoring finished at '+state['utc']+':'+str(len(scores))+' accepted,'+str(len(missing))+' missing. Offline analysis returncode='+str(result.returncode)+'. All scientific outputs remain on Pod.\n');break
  if cost>=545 or time.time()>deadline-120:
   if alive(score_pid):os.killpg(score_pid,signal.SIGTERM)
   write_json(OUT/'budget_time_stop.json',{'utc':state['utc'],'reason':'aggregate550USD/original24h reserve guard','pod_not_stopped':True,'pod_lease_continues_until_user_stops_it':True});break
  if not state['score_process_alive'] and len(keys)<24000:
   write_json(OUT/'needs_attention.json',{'utc':state['utc'],'reason':'scorer exited before all requests finished','completed':len(keys),'logs':'artifacts/rq1-direct-v1/score.log'});break
  time.sleep(45)
finally:
 if wb:wb.finish()
