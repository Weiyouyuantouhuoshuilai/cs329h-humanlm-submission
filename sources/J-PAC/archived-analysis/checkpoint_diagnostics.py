"""Paired adjacent-checkpoint changes and generation lengths, from saved outputs only."""
from pathlib import Path
from collections import defaultdict
import argparse,ast,json,sys,statistics,re,time,hashlib
P=Path('/workspace/cs329h-j-pac7-v1');sys.path.insert(0,str(P/'src'))
from humanlm_project.research_analysis import paired_response_difference
STATES=('stance','emotion','belief','value','goal','communication')
C=Path('/workspace/j-pac7-v1-control');R=Path('/workspace/humanlm-cache/research/rq4-j-pac7-v1')
ap=argparse.ArgumentParser();ap.add_argument('--step',type=int,required=True,choices=[25,75,125,175,200]);args=ap.parse_args()
step=args.step;previous=max(s for s in [0,25,75,125,175] if s<step)
assets=json.loads((C/'assets.json').read_text());samples=json.loads(Path(assets['validation_samples']).read_text());posts=[{**s,'user_id':s['post_id']} for s in samples]
source=ast.parse(Path('/workspace/d-state-native-control-20261204/analyze_jcn_endpoints.py').read_text())
for node in source.body:
 if isinstance(node,ast.FunctionDef) and node.name in ['maps','project','contrast']:exec(compile(ast.Module(body=[node],type_ignores=[]),'original_functions','exec'),globals())
def rows(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
folders={s:R/'evaluations'/f'JPAC7-{s}' for s in [previous,step]}
for d in folders.values():
 assert(d/'summary.json').exists()
 assert json.loads((d/'samples.json').read_text())==samples
panels={s:maps(rows(d/'scores.jsonl')) for s,d in folders.items()}
comparisons={m:contrast(panels[step],panels[previous],m) for m in ['R','S','D']}
lengths={}
for s,d in folders.items():
 gs=rows(d/'generations.jsonl');lengths[s]={}
 for task in ['response',*STATES]:
  items=[g for g in gs if g['task']==task];words=[len(re.findall(r'\S+',g.get('parsed',{}).get('value',''))) for g in items if g.get('status')=='generated']
  lengths[s][task]={'mean_parsed_words':statistics.mean(words),'median_parsed_words':statistics.median(words),'strict_format_valid':sum(g.get('parsed',{}).get('strict_format_valid') is True for g in items),'truncated':sum(g.get('finish_reason')=='length' for g in items),'n':len(items)}
payload={'step':step,'previous':previous,'paired_changes':comparisons,'generation_lengths':lengths,'source_scores_sha256':{s:hashlib.sha256((d/'scores.jsonl').read_bytes()).hexdigest() for s,d in folders.items()},'new_model_or_Judge_calls':0,'limits':['Nominal exploratory intervals, one training seed, no multiplicity correction','Validation parsed answer words; unlike response training raw words, exclude thinking','Does not identify a causal PAC effect']}
out=R/'analysis/endpoints'/f'checkpoint{step}_diagnostics.json';out.write_text(json.dumps(payload,indent=2)+'\n')
print(json.dumps(payload))
