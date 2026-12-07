"""Offline differential test of direct-state Judge prompts/parsing; zero network calls."""
import ast,asyncio,contextlib,io,json,os,re,sys,time,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'evaluation')]
from humanlm_project.protocol import STATES,STATE_CONFIG,messages_for,judge_prompt
from humanlm_project.official_judge import context,extract,group
from humanlm_project.io import read_json,write_json
path=ROOT/'external/humanlm/humanlm_train/verl-recipe-humanlm/humanlm/metrics/state_reward.py';tree=ast.parse(path.read_text())
nodes=[n for n in tree.body if (isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='STATE_PROMPT_BATCHED' for x in n.targets)) or (isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in ['extract_usage','compute_batch_score'])]
from humanlm_project.official_judge import source_path
util=source_path();utree=ast.parse(util.read_text());unodes=[n for n in utree.body if isinstance(n,ast.FunctionDef) and n.name in ['strip_system_prompt','parse_messages']];ns={'re':re,'json':json};exec(compile(ast.Module(body=unodes,type_ignores=[]),str(util),'exec'),ns)
scope={'re':re,'json':json,'asyncio':asyncio,'time':time,'os':os,'parse_messages':ns['parse_messages'],'extract_json':extract};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
raw='{"key_points":"offline reference points","1":{"thought":"offline candidate comparison","score":0.37}}';captured=[]
async def mock(**kwargs):
 captured.append(kwargs);return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=raw))],usage={})
sys.modules['litellm']=types.SimpleNamespace(acompletion=mock)
sample=read_json(ROOT/'data/validation_panel_500.json')[0];results=[]
for task in STATES:
 candidate='Offline candidate for '+task
 info={'state_name':task,'state_desc':STATE_CONFIG[task]['desc'],'raw_prompt':json.dumps(messages_for(sample,task))}
 with contextlib.redirect_stdout(io.StringIO()):native=asyncio.run(scope['compute_batch_score']('reddit',[candidate],sample['completion'],info,model='anthropic/claude-haiku-4.5',temperature=0,max_tokens=4096))
 assert captured[-1]['messages'][0]['content']==judge_prompt(sample,task,candidate)
 assert native[0]['score']==group(raw,1)[0]['score']==.37
 results.append({'task':task,'judge_prompt_byte_equal':True,'native_score_equal':True})
result={'passed':True,'cases':results,'new_api_calls':0,'scope':'unmodified upstream function AST with mocked transport, native context and JSON extraction; all six direct-state tasks'};write_json(ROOT/'artifacts/rq1-direct-v1/native_differential_audit.json',result);print(json.dumps(result))
