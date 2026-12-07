"""Reconcile completed generation forecasts only; no paid/model/Judge calls."""
import pathlib,json,time,sys,math
sys.path.insert(0,'/workspace/cs329h-research-jcn-20261203/src')
from humanlm_project.budget import Ledger
from humanlm_project.io import write_json
C=pathlib.Path('/workspace/jcn-control');ROOT=pathlib.Path('/workspace/humanlm-cache/research')
paths=[ROOT/'jcn-20261203/evaluations/Jfix276/modal_call.json',ROOT/'evaluations/C150/modal_call.json']
L=Ledger(ROOT/'shared/JCN-20261203_total_budget.json',limit=250,reserve=0,strict_limit=True)
completed=set();changes=[]
while time.time()<json.loads((C/'stage.json').read_text())['deadline_unix']:
 for p in paths:
  if p in completed or not p.exists():continue
  receipt=json.loads(p.read_text())
  if receipt.get('state')!='collected':continue
  key='modal/'+receipt['manifest_sha256'];stamp=p.stat().st_mtime
  def update(data):
   e=next(e for e in data['entries'] if e['key']==key)
   if e.get('actual_usd') is not None:return
   wall=max(0,stamp-e['time']);forecast=math.ceil((wall+245)*.00094148+.10)
   if forecast<e['reserved_usd']:
    changes.append({'key':key,'old_upper':e['reserved_usd'],'new_upper':forecast,'closed_receipt_wall_s':wall,'actual_invoice_unknown':True})
    e.setdefault('original_reserved_usd',e['reserved_usd']);e['reserved_usd']=float(forecast)
    e['reconciliation_basis']='Closed receipt wall +245s overhead plus USD0.10 buffer, rounded up; configured A10080/4CPU/64GiB; forecast not invoice'
  L._locked(update);completed.add(p)
  write_json(C/'completed-generation-forecast-watch.json',{'unix_time':time.time(),'changes':changes,'cap_unchanged':250,'actual_invoice_unknown':True,'no_paid_calls':True})
 if len(completed)==len(paths):break
 time.sleep(15)
