"""Exercise actual learner-dataset and agent-loop prompt paths with mocked model server, CPU only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.nice(10)
import ast,json,copy,asyncio,contextlib,types,logging
from pathlib import Path
from typing import Any,Optional
from uuid import uuid4
import torch,pyarrow.parquet as pq
from transformers import AutoTokenizer
from omegaconf import OmegaConf
import sys
ROOT=Path('/workspace/cs329h-runpod');sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.training_data import upstream_mapper
RT=ROOT/'artifacts/training-bootstrap/runtime-v8';OUT=ROOT/'analysis/output/runpod/rq1/historical_training_audit'
torch.set_num_threads(2)
config=json.loads((ROOT/'artifacts/runpod-bootstrap/resolved_config.json').read_text());tok=AutoTokenizer.from_pretrained('/workspace/humanlm-cache/models/qwen3-8b',local_files_only=True);tok.chat_template=(RT/'recipe/humanlm/chat_templates/qwen3_multi_role_template_think.jinja').read_text()
# Extract only functions used on a text-only CPU tokenizer path; no runtime/module initialization.
g={'torch':torch,'F':torch.nn.functional}
for file,names in [(RT/'verl/utils/torch_functional.py',{'postprocess_data','pad_sequence_to_length'}),(RT/'verl/utils/model.py',{'compute_position_id_with_mask'})]:
 nodes=[]
 for n in ast.parse(file.read_text()).body:
  if isinstance(n,ast.FunctionDef) and n.name in names:
   n.decorator_list=[];n.returns=None
   for a in n.args.args:a.annotation=None
   nodes.append(n)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),'<native-text-path>','exec'),g)
mapper,_=upstream_mapper();format_persona=mapper.make_map_fn.__func__.__globals__['format_persona']
tree=ast.parse((RT/'recipe/humanlm/state_dataset.py').read_text());cl=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='StateDataset');cl=copy.deepcopy(cl);cl.bases=[];cl.decorator_list=[];cl.body=[n for n in cl.body if isinstance(n,ast.FunctionDef) and n.name in ['__getitem__','_build_messages','_get_state_system_prompt','_replace_system_prompt','_replace_qwen3_system']]
ns={**g,'copy':copy,'json':json,'re':__import__('re'),'format_persona':format_persona,'Optional':Optional,'logger':logging.getLogger('offline-parity'),'verl_F':types.SimpleNamespace(postprocess_data=g['postprocess_data'])};exec(compile(ast.Module(body=[cl],type_ignores=[]),'<actual-StateDataset>','exec'),ns)
allrows=pq.read_table('/workspace/humanlm-cache/data/opinion-50p/train.parquet').to_pylist();indices=list(range(16))+[len(allrows)-1]+[i*(len(allrows)-1)//15 for i in range(16)];indices=sorted(set(indices));rows=[allrows[i] for i in indices]
class Store:
 def __getitem__(self,i):return copy.deepcopy(rows[i])
m=ns['StateDataset'].__new__(ns['StateDataset']);m.dataframe=Store();m._original_len=len(rows);statecfg=json.loads((RT/'recipe/humanlm/state_config/sebvgcr.json').read_text());m.state_names=list(statecfg);m.augment_with_states=True;m.is_train=True;m.processor=None;m.enable_hetero_think=True;m.apply_chat_template_kwargs=config['data']['apply_chat_template_kwargs'];m.tokenizer=tok;m.prompt_key='prompt';m.image_key='images';m.video_key='videos';m.additional_generation_prompt='';m.max_prompt_length=5120;m.truncation='error';m.return_full_prompt=False;m.need_tools_kwargs=False;m.state_system_prompts={k:(RT/'recipe/humanlm/state_config'/v['system_prompt']).resolve().read_text() for k,v in statecfg.items()}
# Actual agent run body; only the model transport is replaced by a recording stub.
tree=ast.parse((RT/'recipe/humanlm/humanlm_agent_loop.py').read_text());fn=copy.deepcopy(next(n for n in ast.walk(tree) if isinstance(n,ast.AsyncFunctionDef) and n.name=='run'));fn.returns=None
for arg in fn.args.args:arg.annotation=None
@contextlib.contextmanager
def timer(*args):yield
class Output:
 def __init__(self,**kw):self.__dict__.update(kw);self.extra_fields={}
agentns={'copy':copy,'uuid4':uuid4,'simple_timer':timer,'AgentLoopOutput':Output,'Any':Any};exec(compile(ast.Module(body=[fn],type_ignores=[]),'<actual-agent-run>','exec'),agentns)
class Server:
 async def generate(self,**kw):self.last=kw;return types.SimpleNamespace(token_ids=[],log_probs=None,num_preempted=0)
class Agent:
 async def process_vision_info(self,messages):return {}
agent=Agent();agent.config=OmegaConf.create(config);agent.tokenizer=tok;agent.apply_chat_template_kwargs=config['data']['apply_chat_template_kwargs'];agent.server_manager=Server();agent.response_length=1024
report={'scope':'Offline differential of actual saved source bodies with real tokenizer, mocked model transport. No generation, gradient update or Judge API calls. Not a historical live-batch trace.','source_rows':indices,'checked_prompts':0,'token_mismatches':[],'sampling_mismatches':[],'tasks':{}}
async def main():
 agent.loop=asyncio.get_running_loop()
 for taskidx,task in enumerate(m.state_names):
  for j in range(len(rows)):
   item=m.__getitem__(taskidx*len(rows)+j);out=await agentns['run'](agent,{'temperature':.8,'top_p':1,'top_k':-1,'max_tokens':1024},raw_prompt=item['raw_prompt'],extra_info=item['extra_info'])
   learner=item['raw_prompt_ids'];rollout=out.prompt_ids;report['checked_prompts']+=1
   if learner!=rollout:report['token_mismatches'].append({'source_row':indices[j],'task':task,'learner_tokens':len(learner),'rollout_tokens':len(rollout)})
   sp=agent.server_manager.last['sampling_params']
   if sp.get('max_tokens')!=1024 or sp.get('extra_args',{}).get('humanlm_no_repeat_ngram_size',0)!=0:report['sampling_mismatches'].append({'source_row':indices[j],'task':task})
  report['tasks'][task]={'prompts':len(rows),'global_max_tokens':1024,'training_no_repeat':0}
asyncio.run(main());(OUT/'rollout_prompt_token_parity.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
