"""CPU experiment: native manager -> terminal tensor -> native GRPO -> native policy derivative."""
import ast,asyncio,contextlib,copy,hashlib,importlib.util,io,json,os,re,sys,types
from collections import Counter
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import native_cpu_harness as audit
import socket
def forbidden(*a,**kw):raise RuntimeError('CPU audit forbids network/CUDA')
socket.create_connection=forbidden;socket.socket.connect=forbidden;torch.cuda._lazy_init=forbidden
runtime=ROOT/'artifacts/research-runtime-offline-ready';source=runtime/'recipe/humanlm/reward_function.py'
tree=ast.parse(source.read_text());cls=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='HumanLMRewardManager')
methods=[copy.deepcopy(n) for n in cls.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in ('_stable_prompt_key','_setup_split','_compute_rewards_async')]
nodes=[copy.deepcopy(n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name.startswith('parse_') or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FIELD_PATTERN' for t in n.targets)]
nodes.append(ast.ClassDef(name='Manager',bases=[],keywords=[],body=methods,decorator_list=[]))
ns={'torch':torch,'np':np,'Counter':Counter,'copy':copy,'re':re,'json':json,'asyncio':asyncio,'OmegaConf':object,'Dict':dict,'List':list,'Any':object,'DataProto':audit.Batch}
exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(source),'exec'),ns)
texts=['style '*13,'style '*24,'style '*75,'style '*303];raw=[f'<communication>{t}</communication>' for t in texts];values=[0.,.45,.55,.75]
async def cached(data_source,generations,ground_truth,metrics,extra_info,**kw):
 return {'state_reward:score':[values[texts.index(g+' ' if g+' ' in texts else g)] for g in generations],'state_reward:metrics_info':['recorded-reward fixture']*len(generations)}
ns['compute_reward']=cached
class Tok:
 def batch_decode(self,ids,skip_special_tokens=False):return [raw[int(row[0])-1] for row in ids] if skip_special_tokens else ['prompt']*len(ids)
responses=torch.tensor([[i+1,9] for i in range(4)]);prompts=torch.ones(4,3,dtype=torch.long);mask=torch.ones(4,2)
batch=audit.Batch({'prompts':prompts,'responses':responses,'attention_mask':torch.ones(4,5,dtype=torch.long)},
 {'data_source':np.array(['fixture']*4),'extra_info':np.array([{'index':0,'state_name':'communication'}]*4,dtype=object),'reward_model':np.array([{'ground_truth':'fixture'}]*4,dtype=object)})
async def rewards(penalty):
 m=ns['Manager']();m.tokenizer=Tok();m.state_config=json.loads((runtime/'recipe/humanlm/state_config/sebvgcr.json').read_text());m.state=list(m.state_config)
 m.separate_generation=True;m.strict_format=True;m.enable_thinking=True;m.enable_state=False;m.add_additional_generation_prompt=False;m.eval_push_to_hub=None
 m._train_metrics_cfg={'response':{'state_reward':{'weight':1.,'kwargs':{}}}};m._val_metrics_cfg={}
 os.environ.pop('HUMANLM_LENGTH_PENALTY_JSON',None)
 if penalty:os.environ['HUMANLM_LENGTH_PENALTY_JSON']=json.dumps({'tasks':['communication'],'spec':{'threshold_words':30,'coefficient':.05,'clip_zero':True,'invalid_policy':'native_zero'}})
 with contextlib.redirect_stdout(io.StringIO()):m._setup_split(False);result=await m._compute_rewards_async(batch,True)
 return result['reward_tensor']
os.environ['HUMANLM_RUN_DIR']=str(ROOT/'artifacts/native-penalty-fixture');Path(os.environ['HUMANLM_RUN_DIR']).mkdir(exist_ok=True)
a=asyncio.run(rewards(False));b=asyncio.run(rewards(True));native,refs=audit.native_math(ROOT/'external/verl-humanlm')
with contextlib.redirect_stdout(io.StringIO()):
 old,_=native['compute_grpo_outcome_advantage'](a,mask,np.array(['g']*4,dtype=object));new,_=native['compute_grpo_outcome_advantage'](b,mask,np.array(['g']*4,dtype=object))
# Native vanilla policy loss and its actual derivative on leaf log-probabilities.
def gradient(adv):
 lp=torch.zeros_like(adv,requires_grad=True);zero=torch.zeros_like(adv)
 result=native['compute_policy_loss_vanilla'](zero,lp,adv,mask,'token-mean',config=audit.Cfg(clip_ratio=.2,clip_ratio_low=None,clip_ratio_high=None,clip_ratio_c=3.,tis_imp_ratio_cap=0.,global_batch_info={}))
 result[0].backward();return lp.grad
before=gradient(old);after=gradient(new)
assert torch.allclose(a.sum(-1),torch.tensor(values))
assert torch.allclose(b.sum(-1),torch.tensor([0.,.45,.475,.295]),atol=1e-6)
assert old[-1,0]>0 and new[-1,0]<0
assert before[-1].mean()<0 and after[-1].mean()>0
report={'scope':'CPU native reward placement and native policy derivative; synthetic fixture: 13/303-word endpoints from recorded case; middle candidates/rewards illustrative; not Qwen/FSDP training',
 'raw_rewards':a.sum(-1).tolist(),'effective_rewards':b.sum(-1).tolist(),'raw_advantages':old[:,0].tolist(),'effective_advantages':new[:,0].tolist(),
 'longest_raw_logprob_gradient':before[-1].mean().item(),'longest_effective_logprob_gradient':after[-1].mean().item(),
 'passed':True,'judge_calls':0,'model_weight_downloads':0,'penalty_selected_for_training':None}
(ROOT/'artifacts/native_penalty_gradient_receipt.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
