import sys,json
from pathlib import Path
sys.path.insert(0,'/workspace/jcn-control')
from jcn_common import setup
setup()
import modal
v=modal.Volume.from_name('cs329h-humanlm-training',create_if_missing=False,version=2)
for label,p in [('H_train_states',Path('/workspace/humanlm-cache/research/evaluations/h-train-states/modal_call.json')),('Jfix0',Path('/workspace/humanlm-cache/research/jcn-20261203/evaluations/Jfix0/modal_call.json'))]:
 if not p.exists():print(label,'NOT_SUBMITTED');continue
 r=json.loads(p.read_text());out={'target':label,'call_id':r.get('call_id'),'receipt_state':r['state']}
 try:out['progress']=json.loads(b''.join(v.read_file(r['prefix']+'/generation_progress.json')))
 except FileNotFoundError:out['progress']='No generation progress published yet'
 try:
  graph=modal.FunctionCall.from_id(r['call_id']).get_call_graph();out['call_graph']=str(graph)[:1500]
 except Exception as e:out['call_graph_error']=type(e).__name__
 print(json.dumps(out))