"""Compare official-checkpoint direct-state behavior without Judge calls."""
from pathlib import Path
import json,csv,re,hashlib,statistics,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.io import digest
B=ROOT/'artifacts/rq1-official-control-v1';O=B/'released_anchor';OUT=ROOT/'analysis/output/runpod/rq1/official_checkpoint_control';OUT.mkdir(parents=True,exist_ok=True)
def load(p):return [json.loads(s) for s in p.read_text().split('\n') if s.strip()]
m=json.loads((O/'manifest.json').read_text());req=load(O/'generation_requests.jsonl');gg=load(O/'generations.jsonl');assert len(gg)==3000 and len({x['cache_key'] for x in gg})==3000
rr={x['cache_key']:x for x in req};assert {x['cache_key'] for x in gg}==set(rr)
for g in gg:
 q=rr[g['cache_key']];assert g['status']=='generated' and g['model_identity']==m['model_identity'] and g['generation_sha256']==hashlib.sha256(g['raw_generation'].encode()).hexdigest() and g['prompt']==q['prompt']
events=load(O/'no_repeat_runtime.jsonl');assert len(events)==3000 and all(x['ngram']==4 for x in events)
verdict=re.compile(r'^\s*(?:NTA|YTA|NAH|ESH|INFO)\b',re.I);reply=re.compile(r'^\s*(?:you\s+(?:are|should|need|can|have|did|don.t|deserve|must)|i\s+(?:agree|completely\s+agree|think\s+you)|it.s\s+(?:okay|understandable)\s+(?:to|that)|thank\s+you\s+for)\b',re.I)
allrows=[];texts={}
for target,gs in [('official_released175',gg),*[(f'own{n}',load(ROOT/f'artifacts/rq1-direct-v1/checkpoint_{n}/generations.jsonl')) for n in [25,175,276]]]:
 for g in gs:
  t=g['parsed']['value'];z={'model':target,'sample_id':g['sample_id'],'user_id':g['user_id'],'task':g['task'],'words':len(t.split()),'tokens':g['output_tokens'],'over15':len(t.split())>15,'reply_marker':bool(verdict.search(t) or reply.search(t)),'verdict_prefix':bool(verdict.search(t)),'strict_format':g['parsed']['strict_format_valid'],'empty':not bool(t.strip()),'length_finish':g['finish_reason']=='length'};allrows.append(z);texts[(target,g['sample_id'],g['task'])]=t
with (OUT/'behavior_features.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
summary=[]
for model in ['official_released175','own25','own175','own276']:
 for task in [None,*m['states']]:
  a=[x for x in allrows if x['model']==model and (task is None or x['task']==task)];summary.append({'model':model,'task':task or 'all','n':len(a),'mean_words':statistics.mean(x['words'] for x in a),'median_words':statistics.median(x['words'] for x in a),'mean_tokens':statistics.mean(x['tokens'] for x in a),'over15_rate':statistics.mean(x['over15'] for x in a),'reply_marker_rate':statistics.mean(x['reply_marker'] for x in a),'verdict_prefix_rate':statistics.mean(x['verdict_prefix'] for x in a),'strict_format_rate':statistics.mean(x['strict_format'] for x in a),'empty':sum(x['empty'] for x in a),'length_finishes':sum(x['length_finish'] for x in a)})
# Fixed previously used first panel example: not selected using the control outcome.
sid=json.loads((ROOT/'data/validation_panel_500.json').read_text())[0]['sample_id'];example={task:{model:texts[(model,sid,task)] for model in ['official_released175','own25','own175','own276']} for task in m['states']}
report={'model_revision':m['model']['revision'],'integrity':'3000unique requests, raw hashes, model identity, same prompts and3000fourgram runtime events verified','scope':'Generation-only behavior comparison. No official direct-state C score, no new Judge calls.','summary':summary,'limits':['Reply markers are lexical proxies, not semantic-error prevalence.','One sampled output per task; no decoding-seed robustness test.','Behavioral differences alone do not identify a training implementation bug.'],'fixed_first_panel_case':example,'judge_calls':0,'runpod_gpu_used':False}
(OUT/'control_results.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
lines=['# Official checkpoint direct-state behavior control','',report['scope'],'','Official checkpoint revision: '+m['model']['revision'],'','|Model|Mean words|Over15|Reply-prefix proxy|Strict format|','|---|---:|---:|---:|---:|']
for z in summary:
 if z['task']=='all':lines.append(f"|{z['model']}|{z['mean_words']:.2f}|{100*z['over15_rate']:.2f}%|{100*z['reply_marker_rate']:.2f}%|{100*z['strict_format_rate']:.2f}%|")
lines+=['',report['integrity'],'',*['- '+x for x in report['limits']],'','All raw outputs/weights and analysis are Pod-only. RunPod GPUs were not used. Official C-score comparison is not available without additional Judge scoring.']
(OUT/'OFFICIAL_CONTROL_RESULTS.md').write_text('\n'.join(lines)+'\n');print(json.dumps({'overall':[x for x in summary if x['task']=='all'],'output':str(OUT),'judge_calls':0}))
