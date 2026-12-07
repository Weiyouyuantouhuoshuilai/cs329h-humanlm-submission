"""Prepare a500x6 fixed-panel RQ1 request bundle for a verified checkpoint; no paid calls."""
import argparse,datetime,json,sys
from pathlib import Path
from jinja2 import Environment
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.io import read_json,write_json,digest
from humanlm_project.protocol import STATES,CHAT_TEMPLATE,messages_for,render_prompt
p=argparse.ArgumentParser();p.add_argument('--config',default='configs/runpod/opinion_joint.json');p.add_argument('--target',required=True);p.add_argument('--model-path',type=Path,required=True);p.add_argument('--output',type=Path,default=ROOT/'artifacts/rq1-direct-v1');a=p.parse_args()
cfg=read_json(ROOT/a.config);out=a.output.resolve();model_path=a.model_path.resolve();assert (model_path/'config.json').exists()
proto=read_json(out/'protocol.json') # An explicit frozen protocol is required for a new run; never silently inherit a new deadline.
panel=read_json(ROOT/'data/validation_panel_500.json');assert len(panel)==500 and digest(panel)==cfg['validation_panel_sha256']==proto['panel_sha256']
if a.target.startswith('checkpoint_'):
 step=int(a.target.rsplit('_',1)[1]);v=read_json(model_path.parent/f'export_verification_step_{step}.json');assert v['status']=='passed';model={'kind':'export','step':step,'path':str(model_path),'verification_sha256':digest(v)}
else:
 assert str(model_path)==cfg['initial_model_local'] and a.target=='base';model={'kind':'initial','path':str(model_path),'repository':cfg['initial_model'],'revision':cfg['initial_revision']}
template=Environment().from_string(CHAT_TEMPLATE);rows=[]
for task in STATES:
 for i,s in enumerate(panel):
  messages=messages_for(s,task);prompt=template.render(messages=messages,tools=[],add_generation_prompt=True,speak_as='HUMAN',enable_thinking=False)
  if i==0:assert prompt==render_prompt(messages,task)
  q={'sample_id':s['sample_id'],'row_hash':s['row_hash'],'user_id':s['user_id'],'post_id':s['post_id'],'task':task,'prompt':prompt,'generation':proto['decoding'],'protocol_hash':digest(proto),'model_identity':digest(model)};q['cache_key']=digest(q);rows.append(q)
manifest={'target':a.target,'sample_count':500,'request_count':3000,'states':list(STATES),'model':model,'model_identity':digest(model),'protocol_sha256':digest(proto),'requests_sha256':digest(rows)}
d=out/a.target;d.mkdir(parents=True,exist_ok=True)
if (d/'manifest.json').exists():assert read_json(d/'manifest.json')==manifest,'Refuse manifest identity collision'
write_json(d/'manifest.json',manifest);(d/'generation_requests.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows));print(json.dumps({'manifest':str(d/'manifest.json'),'requests':len(rows),'paid_calls':0}))
