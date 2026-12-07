"""Read-only GPU/progress sampling, with original budget/time stop for owned RQ1 workers."""
import datetime,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.io import read_json,write_json,append_jsonl
base=ROOT/'artifacts/runpod-bootstrap';out=ROOT/'artifacts/rq1-direct-v1';run=Path('/workspace/humanlm-cache/runs/opinion-joint-276-runpod-20261128')
workers=read_json(out/'workers.json')['workers'];deadline=read_json(out/'protocol.json')['deadline_unix']
def usd(p):
 if not p.exists():return 0
 return sum(e['actual_usd'] if e.get('actual_usd') is not None else e['reserved_usd'] for e in read_json(p).get('entries',[]))
def alive(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z'
 except FileNotFoundError:return False
while True:
 cost=55+max(0,time.time()-datetime.datetime.fromisoformat('2026-11-28T19:20:00+00:00').timestamp())/3600*17.72+usd(run/'api_budget.json')+usd(base/'evaluation_gpu_budget.json')+sum(usd(p) for p in (base/'evaluations').glob('*/api_budget.json'))+sum(usd(p) for p in out.glob('*/api_budget.json'))
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,utilization.memory,memory.used,power.draw','--format=csv,noheader,nounits'],text=True)
 states=[]
 for w in workers:
  p=out/w['target']/'generations.jsonl';n=sum(1 for x in p.open('rb') if x.strip()) if p.exists() else 0
  states.append({**w,'alive':alive(w['pid']),'records':n,'complete':(out/w['target']/'generation_result.json').exists()})
 state={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'estimated_total_upper_usd':cost,'gpu_csv':gpu,'targets':states,'total_cap_usd':read_json(out/'scoring.authorization.json')['total_cap_usd'] if (out/'scoring.authorization.json').exists() else 450}
 authorized_cap=read_json(out/'scoring.authorization.json')['total_cap_usd'] if (out/'scoring.authorization.json').exists() else 450
 if cost>=authorized_cap-5 or time.time()>deadline-120:
  state['guard_stopped']=f'{authorized_cap}USD reserve5 / original24h'
  for w in states:
   if w['alive']:os.killpg(w['pid'],signal.SIGTERM)
 append_jsonl(out/'monitor.jsonl',state);write_json(out/'monitor_latest.json',state);print(json.dumps(state),flush=True)
 score_pid=read_json(ROOT/'artifacts/runpod-migration/AGENT_STATE.json').get('rq1_direct',{}).get('score_pid',0)
 if state.get('guard_stopped') or (not any(w['alive'] for w in states) and not alive(score_pid)):break
 time.sleep(15)
