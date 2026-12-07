"""Pinned upstream JSON extraction and metric validation shared by train/eval."""
import ast,json,math,re,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
_EXTRACT=None
_CONTEXT=None
def source_path():
    explicit=os.environ.get("HUMANLM_OFFICIAL_UTILS")
    if explicit:
        path=Path(explicit)
        if not path.is_file():raise FileNotFoundError("Explicit pinned Judge utility unavailable")
        return path
    candidates=[Path('/workspace/verl/recipe/humanlm/utils.py'),ROOT/'external/humanlm/humanlm_train/verl-recipe-humanlm/humanlm/utils.py']
    path=next((p for p in candidates if p.is_file()),None)
    if path is None:raise FileNotFoundError('Pinned official Judge utility unavailable')
    return path
def context(messages):
    global _CONTEXT
    if _CONTEXT is None:
        path=source_path();tree=ast.parse(path.read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('strip_system_prompt','parse_messages')]
        scope={'re':re,'json':json};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
        _CONTEXT=scope['parse_messages']
    return _CONTEXT(messages)
def extract(raw):
    global _EXTRACT
    if _EXTRACT is None:
        path=source_path()
        node=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='extract_json')
        scope={'re':re};exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),scope)
        _EXTRACT=scope['extract_json']
    return _EXTRACT(raw)
def finite_score(value):
    value=float(value)
    if not math.isfinite(value):raise ValueError('Non-finite Judge score')
    return min(max(value,0.0),1.0)
def group(raw,n):
    result=extract(raw)
    if not isinstance(result,dict):raise ValueError('Official Judge result must be dict')
    key_points=result.pop('key_points')
    if set(map(str,result))!={str(i) for i in range(1,n+1)}:raise ValueError('Candidate set mismatch')
    by_id={str(k):v for k,v in result.items()};output=[]
    for i in range(1,n+1):
        item=by_id[str(i)]
        if not isinstance(item,dict) or 'score' not in item or 'thought' not in item:raise ValueError('Official group item missing required field')
        output.append({'score':finite_score(item['score']),'metrics_info':json.dumps({'key_points':key_points,'thought':item})})
    return output
def states(raw,names):
    result=extract(raw)
    if not isinstance(result,dict) or set(result)!=set(names):raise ValueError('Official six-state key mismatch')
    output={}
    for key,item in result.items():
        if not isinstance(item,dict) or 'score' not in item:raise ValueError('Official state item missing score')
        output[key]=finite_score(item['score'])
    return output
def evaluation(raw,metric,names):
    if metric=='response':return {'response':group(raw,1)[0]['score']}
    if metric=='response_states':return states(raw,names)
    raise ValueError('Unknown evaluation metric')
