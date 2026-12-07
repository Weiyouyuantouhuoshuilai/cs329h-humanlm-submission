"""CPU-only recorded-input audit; no model/API calls, no live configuration changes."""
import ast,asyncio,contextlib,copy,hashlib,io,json,re,sys,types
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets import Dataset
from omegaconf import OmegaConf
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.training_data import upstream_mapper,normalize
from humanlm_project.official_judge import context,group
from humanlm_project.training_reward import group_prompt
UP=ROOT/'external/humanlm/humanlm_train/verl-recipe-humanlm/humanlm'
RT=ROOT/'artifacts/training-bootstrap/runtime-v8/recipe/humanlm'
RUN=Path('/workspace/humanlm-cache/runs/opinion-joint-276-runpod-20261128')
OUT=ROOT/'analysis/output/runpod/rq1/training_adaptation_audit';OUT.mkdir(parents=True,exist_ok=True)
report={'scope':'Offline CPU audit of frozen original276; no new Judge/generation calls; no live changes','limitations':['Mocked tensor fixtures test current persisted implementation, not a recovered historical tensor trace.','Data parity is against pinned public preprocessing, not unavailable author historical subset.']}
def save(): (OUT/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
def canonical(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,default=str)
# All stored training rows versus raw pinned dataset through native mapper.
files=sorted(Path('/workspace/humanlm-cache/huggingface/hub/datasets--snap-stanford--humanual-opinion/snapshots/26afa1a5cfbc2d4318be56ffe0851c29e1b38b81/data').glob('train-*.parquet'))
raw=Dataset(pa.concat_tables([pq.read_table(x) for x in files]));chosen=raw.shuffle(seed=42,keep_in_memory=True).select(range(len(raw)//2))
rows=pq.read_table('/workspace/humanlm-cache/data/opinion-50p/train.parquet').to_pylist()
mapper,valid=upstream_mapper();fn=mapper.make_map_fn('train')
mismatch=[];invalid=0
for i,(source,actual) in enumerate(zip(chosen,rows)):
 source=normalize(source)
 with contextlib.redirect_stdout(io.StringIO()):
  if not valid(source['persona']):invalid+=1;continue
  expected=fn(source,i)
 if canonical(expected)!=canonical(actual):mismatch.append({'row':i,'fields':[k for k in expected if canonical(expected[k])!=canonical(actual.get(k))]})
report['data_parity']={'raw_rows':len(raw),'selected_rows':len(chosen),'stored_rows':len(rows),'invalid_personas':invalid,'mismatches':mismatch[:20],'total_mismatches':len(mismatch)};save();print('DATA',report['data_parity'],flush=True)
# Native original prompt builder AST, cut immediately before transport/retries.
metric=ast.parse((UP/'metrics/state_reward.py').read_text());ns={'json':json,'parse_messages':context}
for n in metric.body:
 if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='STATE_PROMPT_BATCHED' for t in n.targets):exec(compile(ast.Module(body=[n],type_ignores=[]),'<native-template>','exec'),ns)
f=copy.deepcopy(next(n for n in metric.body if isinstance(n,ast.AsyncFunctionDef) and n.name=='compute_batch_score'))
stop=next(i for i,n in enumerate(f.body) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='repeat')
f.body=f.body[:stop]+[ast.Return(value=ast.Name(id='prompt',ctx=ast.Load()))];ast.fix_missing_locations(f)
exec(compile(ast.Module(body=[f],type_ignores=[]),'<native-prompt-prefix>','exec'),ns)
statecfg=json.loads((RT/'state_config/sebvgcr.json').read_text())
def key(c,g):return hashlib.sha256((c+'\0'+g).encode()).hexdigest()
lookup=defaultdict(list)
for r in rows:lookup[key(context(json.loads(r['extra_info']['raw_prompt'])),r['reward_model']['ground_truth'])].append(r)
counts=Counter();problems=[];records=[]
async def audit_prompts():
 for path in sorted((RUN/'judge_raw').glob('*.json')):
  d=json.loads(path.read_text());prompt=d.get('prompt','');match=re.search(r'<\|The Start of Generated (\w+)s\|>\n(\{.*?\})\n<\|The End of Generated',prompt,re.S)
  if not match:counts['not_group_prompt']+=1;continue
  task=match[1];generations=list(json.loads(match[2]).values())
  c=prompt.split('<|The Start of Context|>\n',1)[1].split('\n<|The End of Context|>',1)[0]
  gt=prompt.split('<|The Start of Ground Truth Response|>\n',1)[1].split('\n<|The End of Ground Truth Response|>',1)[0]
  matched=lookup.get(key(c,gt),[]);counts['raw_group_requests']+=1;counts['task_'+task]+=1
  if not matched:counts['unmatched_train_context_ground_truth']+=1;problems.append({'file':path.name,'reason':'context_ground_truth_not_in_train'});continue
  r=matched[0];extra={**r['extra_info'],'state_name':task,'state_desc':statecfg[task]['desc']}
  with contextlib.redirect_stdout(io.StringIO()):native=await ns['compute_batch_score'](r['data_source'],generations,gt,extra)
  adapter=group_prompt(generations,gt,extra)
  if native==prompt and adapter==prompt:counts['full_native_and_adapter_prompt_equal']+=1
  else:counts['prompt_mismatch']+=1;problems.append({'file':path.name,'native_equal':native==prompt,'adapter_equal':adapter==prompt})
  try:
   rawreturn=d['response']['choices'][0]['message']['content'];values=group(rawreturn,len(generations))
   records.append({'file':path.name,'task':task,'generations':generations,'scores':[v['score'] for v in values],'row':r})
  except Exception:counts['unusable_return_for_fixture']+=1
asyncio.run(audit_prompts());report['real_request_parity']={'counts':dict(counts),'problems':problems[:30],'total_problems':len(problems)};save();print('PROMPTS',report['real_request_parity'],flush=True)
# Current native manager vs runtime manager, offline mocked reward service.
# Tests unequal lengths, interleaved groups, duplicate candidates and malformed output.
base_globals={'torch':torch,'np':np,'Counter':Counter,'copy':copy,'re':re,'json':json,'asyncio':asyncio,'OmegaConf':OmegaConf,'Dict':dict,'List':list,'Any':object}
sys.modules['wandb']=types.SimpleNamespace(run=None)
class Batch:
 def __init__(self,b,nt):self.batch=b;self.non_tensor_batch=nt;self.meta_info={'global_steps':37}
 def __len__(self):return len(self.non_tensor_batch['data_source'])
class Tok:
 def __init__(self,strings):self.strings=strings
 def batch_decode(self,ids,skip_special_tokens=False):return [self.strings[int(row[0])] if skip_special_tokens else 'fixture prompt' for row in ids]
async def fixture(src,width=6):
 tree=ast.parse(src);cl=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='HumanLMRewardManager')
 needed=['_stable_prompt_key','_setup_split','_compute_rewards_async']
 g={**base_globals,'DataProto':Batch}
 nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name.startswith('parse_')]
 nodes += [n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FIELD_PATTERN' for t in n.targets)]
 fixtureclass=ast.ClassDef(name='Manager',bases=[],keywords=[],body=[copy.deepcopy(n) for n in cl.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in needed],decorator_list=[])
 nodes.append(fixtureclass);ast.fix_missing_locations(fixtureclass)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),'<manager-offline>','exec'),g)
 selected=[]
 for task in statecfg:
  rec=next(x for x in records if x['task']==task and len(x['generations'])==4 and all(x['generations']))
  selected.append(rec)
 strings={};tasks=[];sources=[];extras=[];truths=[];expected=[];groupids=[];lengths=[]
 # Interleave groups; append duplicate and invalid candidate per group.
 requests={}
 for j,rec in enumerate(selected):
  requests[(rec['task'],j)]={v:s for v,s in zip(rec['generations'],rec['scores'])}
 for k in range(width):
  for j,rec in enumerate(selected):
   h=rec['task'];i=len(tasks);valid=k!=5;value=rec['generations'][k] if k<4 else rec['generations'][0]
   strings[i+1]=f'<{h}>\n{value}\n</{h}>' if valid else 'malformed output'
   tasks.append(h);sources.append('reddit');extras.append({**rec['row']['extra_info'],'index':j,'state_name':h});truths.append(rec['row']['reward_model']);expected.append(requests[(h,j)][value] if valid else 0.0);groupids.append(str(j));lengths.append(2+(i%7))
 async def mocked_reward(data_source,generations,ground_truth,metrics,extra_info):
  vals=requests[(extra_info['state_name'],extra_info['index'])]
  return {'state_reward:score':[vals.get(v,0.) if v else 0. for v in generations],'state_reward:metrics_info':['']*len(generations)}
 g['compute_reward']=mocked_reward
 m=g['Manager']();m.tokenizer=Tok(strings);m.state_config=statecfg;m.state=list(statecfg);m.separate_generation=True;m.strict_format=True;m.enable_thinking=True;m.enable_state=False;m.add_additional_generation_prompt=False;m.eval_push_to_hub=None;m._train_metrics_cfg={'response':{'state_reward':{'weight':1.,'kwargs':{}}}};m._val_metrics_cfg={};m._setup_split(False)
 size=10;responses=torch.zeros((len(tasks),size),dtype=torch.long)
 responses[:,0]=torch.arange(1,len(tasks)+1)
 mask=torch.zeros((len(tasks),size+1),dtype=torch.long);mask[:,0]=1
 for i,n in enumerate(lengths):mask[i,1:n+1]=1
 batch=Batch({'responses':responses,'prompts':torch.ones((len(tasks),1),dtype=torch.long),'attention_mask':mask},{'data_source':np.array(sources),'extra_info':np.array(extras,dtype=object),'reward_model':np.array(truths,dtype=object)})
 result=await m._compute_rewards_async(batch,True);reward=result['reward_tensor']
 expect_tensor=torch.zeros_like(reward)
 for i,n in enumerate(lengths):expect_tensor[i,n-1]=expected[i]
 return reward,expect_tensor,np.array(groupids),mask[:,1:],len(selected)
with contextlib.redirect_stdout(io.StringIO()):
 original,expected,ids,mask,groups=asyncio.run(fixture((UP/'reward_function.py').read_text()))
 runtime,expected2,_,_,_=asyncio.run(fixture((RT/'reward_function.py').read_text()))
 original4,expected4,ids4,mask4,_=asyncio.run(fixture((UP/'reward_function.py').read_text(),4))
 runtime4,_,_,_,_=asyncio.run(fixture((RT/'reward_function.py').read_text(),4))
report['actual_group4_mapping_fixture']={'groups':7,'candidates':28,'native_runtime_exact_equal':bool(torch.equal(original4,runtime4)),'matches_expected':bool(torch.allclose(runtime4,expected4))}
report['reward_mapping_fixture']={'groups':groups,'candidates':len(ids),'covers':'all7tasks, interleaving, duplicate candidates, malformed format, unequal response lengths','native_matches_expected':bool(torch.allclose(original,expected)),'runtime_matches_expected':bool(torch.allclose(runtime,expected2)),'native_runtime_exact_equal':bool(torch.equal(original,runtime)),'max_error':float((runtime-expected).abs().max())}
# Actual GRPO function extracted without imports/decorators; compare explicit group formula.
tree=ast.parse((ROOT/'artifacts/training-bootstrap/runtime-v8/verl/trainer/ppo/core_algos.py').read_text());f=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='compute_grpo_outcome_advantage'));f.decorator_list=[]
for a in f.args.args:a.annotation=None
f.returns=None;g={'torch':torch,'defaultdict':defaultdict};exec(compile(ast.Module(body=[f],type_ignores=[]),'<native-grpo>','exec'),g)
adv,_=g[f.name](runtime,mask,ids)
score=expected.sum(-1);reference=torch.zeros_like(runtime)
for idx in set(ids):
 ix=np.where(ids==idx)[0];s=score[ix];reference[ix]=((s-s.mean())/(s.std()+1e-6))[:,None]*mask[ix]
report['grpo_fixture']={'matches_explicit_group_formula':bool(torch.allclose(adv,reference)),'max_error':float((adv-reference).abs().max()),'caveat':'6candidate stress groups test math; historical rollout groups are4. No historical tensor-level replay trace was persisted.'};save();print('MAPPING',report['reward_mapping_fixture'],report['grpo_fixture'],flush=True)

adv4,_=g[f.name](runtime4,mask4,ids4)
score4=expected4.sum(-1);ref4=torch.zeros_like(runtime4)
for idx in set(ids4):
 ix=np.where(ids4==idx)[0];sc=score4[ix];ref4[ix]=((sc-sc.mean())/(sc.std()+1e-6))[:,None]*mask4[ix]
report['actual_group4_grpo_fixture']={'matches_explicit_formula':bool(torch.allclose(adv4,ref4)),'max_error':float((adv4-ref4).abs().max())};save();print('GROUP4',report['actual_group4_mapping_fixture'],report['actual_group4_grpo_fixture'],flush=True)
