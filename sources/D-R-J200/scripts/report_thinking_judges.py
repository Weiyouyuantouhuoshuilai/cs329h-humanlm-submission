"""Render only the small aggregate produced remotely; no raw downloads/API calls."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
NAMES={'qwen32_thinking':'Qwen3-32B thinking / SiliconFlow FP8','gptoss120_medium':'gpt-oss-120b medium / Crusoe BF16'}
STATES=['stance','emotion','belief','value','goal','communication']
def f(x):
 return '—' if x is None else str(x) if isinstance(x,int) else f'{x:.5f}' if isinstance(x,float) else str(x)
def interval(x):
 return '—' if not x else '['+', '.join(f(z) for z in x)+']'
def main():
 d=json.loads((ROOT/'artifacts/open-judge-thinking-summary.json').read_text());lines=['# Thinking Judges on the fixed 500-example panel','',
 'The panel reuses Base (Q) and released step-175 (H) outputs and Haiku scores. R measures response alignment, S the states expressed in the reply, and D consistency of separately predicted states.','',
 'Each Judge was assigned 8,000 primary scores and 800 repeats across 50 examples, two policies and eight tasks. Missing results stay missing. Contrasts use common valid Q/H cases with Haiku. The study used no blinded human ratings.','',
 'Qwen moved from DeepInfra to SiliconFlow, with the same weights, thinking on, temperature 0.6, top_p 0.95, top_k 20 and max_tokens 16384. The provider did not support min_p. Retired DeepInfra results are archived separately and its charges remain in the ledger. gpt-oss used Crusoe medium, temperature 0 and max_tokens 16384. Differences in providers and decoding confound the thinking comparison.','']
 b=d['budget'];total=sum(x['actual_api_usd'] for x in d['billing'].values())
 lines += ['## Coverage and cost','', '|Judge|Primary scores / 8000|Coverage|Confirmed API USD including repeats and retired attempts|Repeat pairs for mean R/S/D|','|---|---:|---:|---:|---|']
 for name,x in d['models'].items():
  repeat=x['repeats'];ns='/'.join(str(repeat[k]['n']) for k in ['R','S_mean','D_mean'])
  lines.append('|'+NAMES.get(name,name)+'|'+str(x['accepted_jobs'])+'|'+f(x['coverage'])+'|'+f(d['billing'][name]['actual_api_usd'])+'|'+ns+'|')
 lines+=['',f'Confirmed API total USD {total:.5f}. API ledger including 6% buffer USD {b["settled_api_usd"]:.5f}. CPU and storage reserve USD {b["compute_storage_reserved"]:.2f}. There are {len(b["pending"])} pending charges with an upper bound of USD {sum(b["pending"].values()):.5f}. The cap was USD {b["cap"]:.2f}. Earlier stages cost about USD 5.998.','',
 'Raw outputs, requests, errors and per-example scores remain at Modal Volume cs329h-humanlm-training:/research/open-judge-thinking-20261201. Local files contain the report and small aggregates.','']
 lines+=['## Findings','','gpt-oss-120b medium covered the full panel, was faster than the tested Qwen service, and had small repeat variation on R and D. Its S/D changes differ from Haiku and belong to a distinct scoring protocol. Joint four-candidate training rewards require separate evidence.','','Thinking did not resolve scoring discrepancies. gpt-oss low also uses reasoning. Its R/S mean changes are closer to Haiku, while medium has higher item-level correlations and better R/S repeat agreement. Qwen also changed providers and temperature.','','Qwen and gpt-oss first completed 7,904 and 7,999 primary scores. Retries brought the counts to 7,943 and 8,000. All 57 missing Qwen scores were response-level S requests with HTTP 429 on five attempts. Qwen completed R 1,000, D 6,000 and S 943. Repeat coverage was 798 for Qwen and 800 for gpt-oss. Two Qwen repeats had missing primary scores.','','Five Haiku S scores remain missing. The Haiku/gpt-oss common S panel has 495 examples and the common three-Judge panel has 462. The first table uses the common panel and later tables use each Judge’s largest common-valid subset.','','## Common-panel change from Base to step 175','','|Outcome|Common n|Haiku|Qwen thinking|gpt-oss medium|','|---|---:|---:|---:|---:|']
 for label,z in d.get('all_judge_common_panel',{}).items():
  lines.append('|'+label+'|'+str(z['n'])+'|'+'|'.join(f(z['judges'][name]['H_minus_Q']) for name in ['haiku','qwen32_thinking','gptoss120_medium'])+'|')
 lines+=['','Haiku S improves by about 0.02058 on the 462-example panel and 0.01637 on its 495 valid examples. Both use the same saved scores.','','## Comparison with gpt-oss low','','|Outcome|Low|Medium|','|---|---:|---:|']
 previous=ROOT/'artifacts/open-judge-calibration-summary.json'
 if previous.exists():
  old=json.loads(previous.read_text());a=old['models']['gptoss120'];b=d['models']['gptoss120_medium']
  for label in ['R','S_mean','D_mean']:
   lines.append('|175−Base '+label+'|'+f(a['metrics'][label]['endpoint_effect']['open_H_minus_Q'])+'|'+f(b['metrics'][label]['endpoint_effect']['open_H_minus_Q'])+'|')
  lines.append('|Median per-example Spearman correlation|'+f(a['median_within_policy_metric_spearman'])+'|'+f(b['median_within_policy_metric_spearman'])+'|')
  for label in ['R','S_mean','D_mean']:lines.append('|Repeat MAE '+label+'|'+f(a['repeats'][label]['mae'])+'|'+f(b['repeats'][label]['mae'])+'|')
  lines.append('|Confirmed API USD with 800 repeats|'+f(old['billing']['gptoss120']['actual_api_usd'])+'|'+f(d['billing']['gptoss120_medium']['actual_api_usd'])+'|')
 lines+=['','## Clustered intervals under the current settings','','|Judge and outcome|Paired n|175−Base|95% user interval|95% post interval|','|---|---:|---:|---|---|']
 for name,x in d['models'].items():
  for label in ['R','S_mean','D_mean','S_communication','D_communication']:
   e=x['metrics'][label]['endpoint_effect'];lines.append('|'+name+'/'+label+'|'+str(e['common_four_way_n'])+'|'+f(e['open_H_minus_Q'])+'|'+interval(e.get('open_delta_user95'))+'|'+interval(e.get('open_delta_post95'))+'|')
 lines+=['','Under gpt-oss medium, communication S rises and D falls and both clustered intervals retain those signs. Qwen agrees in direction, with its user interval for D crossing zero. Overall D and the belief and value results depend on the Judge. Length comparisons are observational.','']
 for name,x in d['models'].items():
  lines+=['## '+NAMES.get(name,name),'','### Mean R, S and D changes from Base to step 175','', '|Outcome|Common n|Haiku Base|Haiku 175|Judge Base|Judge 175|Haiku change|Judge change|Difference|95% user interval|95% post interval|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|','']
  for label in ['R','S_mean','D_mean']:
   e=x['metrics'][label]['endpoint_effect'];values=[label,e['common_four_way_n'],e['haiku_Q_mean'],e['haiku_H_mean'],e['open_Q_mean'],e['open_H_mean'],e['haiku_H_minus_Q'],e['open_H_minus_Q'],e['difference_in_effect']]
   lines.append('|'+ '|'.join(f(z) for z in values)+'|'+interval(e['user95'])+'|'+interval(e['post95'])+'|')
  for prefix in ['S','D']:
   lines+=['','### Per-dimension '+prefix+' changes','', '|Dimension|Common n|Haiku Base to 175|Judge Base to 175|Difference|95% user interval|95% post interval|','|---|---:|---:|---:|---:|---|---|']
   for state in STATES:
    e=x['metrics'][prefix+'_'+state]['endpoint_effect'];lines.append('|'+state+'|'+str(e['common_four_way_n'])+'|'+f(e['haiku_H_minus_Q'])+'|'+f(e['open_H_minus_Q'])+'|'+f(e['difference_in_effect'])+'|'+interval(e['user95'])+'|'+interval(e['post95'])+'|')
  lines+=['','### Per-example error, rankings and repeat agreement','', '|Outcome|Base n/ρ/MAE/bias|175 n/ρ/MAE/bias|Repeat n/MAE/signed difference|','|---|---|---|---|']
  for label,m in x['metrics'].items():
   cells=[]
   for policy in ['Q','H']:
    a=m['policies'][policy];cells.append('/'.join(f(a.get(k)) for k in ['n','spearman','mae','bias']))
   z=x['repeats'].get(label,{});cells.append('/'.join(f(z.get(k)) for k in ['n','mae','mean_signed_difference']))
   lines.append('|'+label+'|'+'|'.join(cells)+'|')
  lines+=['','ρ is within-policy Spearman correlation and bias is Judge minus Haiku. Repeat MAE uses the same 50 examples under both policies. Matching Haiku repeats were unavailable.','',
   '### Judge minus Haiku by output length','', '|Outcome and policy|≤15 words n/bias|16–50|51–100|>100|Spearman ρ for log length and bias|','|---|---|---|---|---|---|']
  for label in ['R','S_communication','D_communication','D_belief','D_value']:
   for policy,z in x['length_diagnostics'].get(label,{}).items():
    cells=[]
    for binname in ['0_15','16_50','51_100','101_100000']:
     a=z['word_bins'][binname];cells.append(str(a['n'])+'/'+f(a['open_minus_haiku']))
    rho=z['log_length_vs_score_residual'].get('spearman');lines.append('|'+label+'/'+policy+'|'+'|'.join(cells)+'|'+f(rho)+'|')
  lines+=['','These are observational associations with length.','', '### Associations among S, D and response scores','', '|Outcome pair|Base Haiku ρ/Judge ρ/n|175 Haiku ρ/Judge ρ/n|Change Haiku ρ/Judge ρ/n|','|---|---|---|---|']
  for pair,z in x['rq1_associations'].items():
   cells=[]
   for k in ['Q','H','changes']:
    a=z[k];cells.append('/'.join([f(a['haiku'].get('spearman')),f(a['open'].get('spearman')),f(a['open'].get('n'))]))
   lines.append('|'+pair+'|'+'|'.join(cells)+'|')
  lines+=['','### Requests and errors','', '```json',json.dumps(d['billing'][name],ensure_ascii=False,indent=2),'```','']
 audit=d.get('request_audit',{})
 lines+=['## Protocol audit and interpretation','', '```json',json.dumps(audit,ensure_ascii=False,indent=2),'```','',
 'Intervals are nominal 95% user- and post-cluster bootstrap intervals. Per-dimension and equivalence diagnostics are exploratory.','',
 'The endpoint scores evaluate one candidate at a time. Training uses joint four-candidate judgments, whose rank and tie behavior requires separate evidence.','']
 config=json.loads((ROOT/'research/stages/open-judge-thinking-20261201.authorized.json').read_text())['judge_configurations']
 lines+=['## Recorded settings and replay commands','','From the research checkout, run .venv-local/bin/python scripts/calibrate_open_judges.py result --stage thinking to read the results or .venv-local/bin/python scripts/report_thinking_judges.py to build the report. The scoring stage is closed.','','```json',json.dumps(config,ensure_ascii=False,indent=2),'```','']
 out=ROOT/'docs/THINKING_JUDGE_RESULTS_20261201_ZH.md';out.write_text('\n'.join(lines).rstrip()+'\n');print(str(out))
if __name__=='__main__':main()
