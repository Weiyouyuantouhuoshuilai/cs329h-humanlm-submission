"""Observe only small remote status/budget metadata. No paid remote Function calls."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.credentials import load_project_env
from humanlm_project.io import read_json,write_json
load_project_env(ROOT,required=('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET'))
import modal
parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['base','qwen235','thinking'],default='base');args=parser.parse_args()
stem={'base':'open-judge-calibration','qwen235':'open-judge-qwen235','thinking':'open-judge-thinking'}[args.stage]
spec=read_json(ROOT/('research/stages/'+stem+'-20261201.authorized.json'))
v=modal.Volume.from_name('cs329h-humanlm-training',create_if_missing=False,version=2);prefix='/research/'+spec['stage_id']+'/'
start=time.time();last=None;history=[]
while time.time()<spec['deadline_unix']+180:
 try:
  for snapshot_attempt in range(5):
   try:
    status=json.loads(b''.join(v.read_file(prefix+'status.json')));budget=status['budget'];break
   except (ValueError,UnicodeError):
    if snapshot_attempt==4:raise
    time.sleep(.3)
  counts=status.get('judges',{});n=sum(x.get('accepted',0)+x.get('repeats',0) for x in counts.values())
  out={'phase':status['phase'],'judges':counts,'api_actual_usd':budget['settled_api_usd']/1.06,'this_stage_api_actual_usd':budget['settled_api_usd']/1.06-spec.get('initial_cumulative_confirmed_api_usd',0),'api_attempts':budget['attempts'],'unknown_or_inflight':len(budget['pending']),'elapsed_stage_minutes':round((time.time()-spec['created_unix'])/60,1),'observed_unix':time.time()}
  if last and n>last[0]:out['recent_accepted_per_minute']=(n-last[0])*60/(time.time()-last[1]);out['estimated_minutes_remaining_at_recent_rate']=(8800*len(spec['judges'])-n)/out['recent_accepted_per_minute']
  if last is None or n!=last[0]:last=(n,time.time())
  now=time.time();current={name:x.get('accepted',0)+x.get('repeats',0) for name,x in counts.items()}
  if history and any(current.get(name,0)<value for name,value in history[-1][1].items()):history=[]
  history.append((now,current));history=[x for x in history if now-x[0]<=300]
  if history and now-history[0][0]>=120:
   span=now-history[0][0];rates={name:(value-history[0][1].get(name,0))*60/span for name,value in current.items()}
   out['rolling_window_seconds']=round(span,1);out['accepted_per_minute_by_judge']=rates
   out['recent_accepted_per_minute']=sum(rates.values())
   remaining=[(8800-current[name])/rate for name,rate in rates.items() if rate>0 and current[name]<8800]
   out['estimated_minutes_remaining_at_recent_rate']=max(remaining) if remaining else None
   out['eta_method']='up to5min, slowest Judge, includes primary+repeats; excludes final analysis/tail uncertainty'
  write_json(ROOT/('artifacts/'+stem+'-observed.json'),out);print(json.dumps(out),flush=True)
  if status['phase'] in ('completed','stopped'):
   # Modal CPU preemption can write stopped/KeyboardInterrupt and then restart
   # the same FunctionCall automatically; do not declare a terminal failure.
   receipt=read_json(ROOT/('artifacts/'+stem+'-run.json'))
   try:modal.FunctionCall.from_id(receipt['call_id']).get(timeout=0)
   except TimeoutError:print(json.dumps({'call_still_pending':True,'phase_snapshot':status['phase'],'note':'May be restarting or finalizing; continue observing'}),flush=True)
   except Exception as exc:print(json.dumps({'terminal_call_error':type(exc).__name__}),flush=True);break
   else:break
 except Exception as e:print(json.dumps({'status_snapshot_updating':True,'observation_only':True}),flush=True)
 time.sleep(30)
