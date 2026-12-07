"""Replay recorded six-state replies through unmodified official compute_score; no API calls."""
import argparse,ast,asyncio,builtins,contextlib,hashlib,io,json,sys,types,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.official_judge import evaluation,extract
from humanlm_project.protocol import STATES
p=argparse.ArgumentParser();p.add_argument('--target',required=True);args=p.parse_args()
source=Path('/workspace/verl/recipe/humanlm/metrics/state_reward_on_response.py')
config=source.parents[1]/'state_config/sebvgc.json'
assert set(json.loads(config.read_text()))==set(STATES)
nodes=[n for n in ast.parse(source.read_text()).body if (isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in ('extract_usage','compute_score')) or (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='STATE_PROMPT_BATCHED' for t in n.targets))]
fixture={}
async def completion(**kwargs):return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=fixture['raw']))],usage={})
mock=types.ModuleType('litellm');mock.acompletion=completion;sys.modules['litellm']=mock
class NetworkDisabled:
    def __init__(self,*a,**kw):raise RuntimeError('Network disabled in offline fixture')
mock=types.ModuleType('openai');mock.AsyncOpenAI=NetworkDisabled;sys.modules['openai']=mock
def fixture_open(path,*a,**kw):
    if str(path).startswith('/dfs/project/kgrlm/common/llm_twin/log_state_reward_on_response_'):return io.StringIO()
    return builtins.open(path,*a,**kw)
scope={'json':json,'asyncio':asyncio,'parse_messages':lambda _: 'Unused parser fixture context','extract_json':extract,'open':fixture_open}
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),scope)
def native(raw):
    fixture['raw']=raw
    with contextlib.redirect_stdout(io.StringIO()):
        d=asyncio.run(scope['compute_score']('fixture','candidate','reference',{'raw_prompt':'[]'},str(config),max_retry=1,model='offline-recording',temperature=0,max_tokens=4096))
    return {k:v for k,v in d.items() if k!='metrics_info'}
known={s:{'thought':'fixture','score':.5} for s in STATES}
assert native(json.dumps(known))=={s:.5 for s in STATES},'Fixture failed known-valid control'
try:native(json.dumps({'stance':known['stance']}))
except Exception:pass
else:raise AssertionError('Fixture failed known-invalid control')
out=ROOT/'artifacts/runpod-bootstrap/evaluations'/args.target
jobs={x['attempt_id']:x['task'] for x in (json.loads(line) for line in (out/'judge_attempts.jsonl').read_text().split('\n') if line.strip())};counts=collections.Counter();differences=[]
for path in (out/'judge_raw').glob('anthropic-*.json'):
    if jobs.get(path.stem)!='response_states':continue
    resp=json.loads(path.read_text()).get('response',{})
    if resp.get('model')!='claude-haiku-4-5-20251001' or resp.get('stop_reason')!='end_turn':counts['transport_excluded']+=1;continue
    raw=''.join(x.get('text','') for x in resp['content'] if x.get('type')=='text');a=b=None
    try:a=native(raw)
    except Exception:pass
    try:b=evaluation(raw,'response_states',STATES)
    except Exception:pass
    if a is None and b is None:counts['both_reject']+=1
    elif a is not None and b is not None and a==b:counts['both_accept_identical_scores']+=1
    else:counts['unexpected_difference']+=1;differences.append(path.name)
valid={x['sample_id'] for x in (json.loads(line) for line in (out/'scores.anthropic.jsonl').read_text().split('\n') if line.strip()) if x['metric']=='response_states'}
missing=collections.Counter(x['sample_id'] for x in map(json.loads,([line for line in (out/'score_failures.anthropic.jsonl').read_text().split('\n') if line.strip()] if (out/'score_failures.anthropic.jsonl').exists() else [])) if x['metric']=='response_states' and x['sample_id'] not in valid)
report={'status':'passed' if not differences else 'failed','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'native_six_state_config':str(config),'fixture_controls':'known valid and invalid controls passed; network mocked/disabled','scope':'Unmodified pinned official async function; recorded replies; compare parser and score extraction only, not prompt reconstruction. No additional paid calls.','counts':dict(counts),'unexpected_files':differences,'missing_state_jobs':len(missing),'failed_attempt_counts_per_missing_job':sorted(missing.values())}
p=out/'actual_evaluation_parser_differential.json'
if p.exists() and json.loads(p.read_text()).get('counts',{}).get('unexpected_difference')==492:
    old=json.loads(p.read_text());old['status']='invalid_fixture_superseded';old['reason']='Invalid initial fixture omitted a required prompt constant and used seven-task sebvgcr; corrected fixture includes official constant, six-state sebvgc and known-valid/invalid controls. Actual evaluation configuration was already six-state.'
    (out/'invalid_fixture_seven_task_config.json').write_text(json.dumps(old,indent=2)+'\n')
p.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='unexpected_files'}))
if differences:raise RuntimeError('Actual parser differential mismatch; inspect preserved records')
