"""Offline direct-state attribution. No inference, API, configuration edits or training."""
import json,csv,re,math,hashlib,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.official_judge import extract
B=ROOT/'artifacts/rq1-direct-v1';OUT=ROOT/'analysis/output/runpod/rq1/error_attribution';OUT.mkdir(parents=True,exist_ok=True)
def load(p):return [json.loads(s) for s in p.read_text().split('\n') if s.strip()]
scores={ (x['target'],x['sample_id'],x['task']):x for x in load(B/'scoring/scores.jsonl') if x.get('status')=='ok'}
assert len(scores)==24000
judgment=re.compile(r'^\s*(?:NTA|YTA|NAH|ESH|INFO)\b',re.I)
advice=re.compile(r'^\s*(?:you\s+(?:are|should|need|can|have|did|don.t|deserve|must)|i\s+(?:agree|completely\s+agree|think\s+you)|it.s\s+(?:okay|understandable)\s+(?:to|that)|thank\s+you\s+for)\b',re.I)
reason_patterns={'length_mention':r'\b(?:word limit|15 words|fifteen words|too long|overly long|verbose|verbosity|length constraint|exceeds? (?:the )?(?:length|word))\b','reply_or_advice_mention':r'\b(?:advice|advising|direct reply|direct response|responds directly|responding directly|reassurance|reassur|reply rather|response rather)\w*','semantic_mismatch_mention':r'\b(?:misalign|contradict|incorrect|wrong|not supported|unsupported|hallucinat|speculat|not capture|does not capture|misses|unrelated|off.topic)\w*'}
rows=[];texts={};examples=[]
for target in ['base',*[f'checkpoint_{n}' for n in [25,75,125,175,200,225,276]]]:
 for g in load(B/target/'generations.jsonl'):
  k=(target,g['sample_id'],g['task']);s=scores[k];assert s['generation_key']==g['cache_key'] and s['generation_sha256']==g['generation_sha256'] and s['model_identity']==g['model_identity']
  text=g['parsed']['value'];wc=len(text.split());rxwc=len(re.findall(r"\b[\w]+(?:['’-][\w]+)*\b",text));thought=''
  try:
   d=extract(s['raw_output']);item=d.get(1,d.get('1',{}));thought=str(item.get('thought',''))
  except Exception:pass
  row={'target':target,'step':0 if target=='base' else int(target.split('_')[-1]),'sample_id':g['sample_id'],'user_id':g['user_id'],'post_id':g['post_id'],'task':g['task'],'score':float(s['score']),'words':wc,'regex_words':rxwc,'over15':wc>15,'over15_regex':rxwc>15,'tokens':g['output_tokens'],'finish_reason':g['finish_reason'],'strict_format_valid':g['parsed']['strict_format_valid'],'empty':not bool(text.strip()),'judgment_prefix':bool(judgment.search(text)),'reply_prefix':bool(advice.search(text))}
  row['reply_like_marker']=row['judgment_prefix'] or row['reply_prefix']
  for label,pat in reason_patterns.items():row['judge_'+label]=bool(re.search(pat,thought,re.I))
  rows.append(row);texts[k]={'prediction':text,'judge_thought':thought}
df=pd.DataFrame(rows);assert len(df)==24000 and not df.duplicated(['target','sample_id','task']).any();df.to_csv(OUT/'per_output_features.csv',index=False)
summary=[]
for (step,task),d in df.groupby(['step','task']):
 z={'step':int(step),'task':task,'n':len(d),'mean_score':float(d.score.mean()),'mean_words':float(d.words.mean()),'median_words':float(d.words.median()),'over15_rate':float(d.over15.mean()),'over15_regex_rate':float(d.over15_regex.mean()),'reply_marker_rate':float(d.reply_like_marker.mean()),'judgment_prefix_rate':float(d.judgment_prefix.mean()),'empty':int(d['empty'].sum()),'length_finishes':int((d.finish_reason=='length').sum()),'strict_format_rate':float(d.strict_format_valid.mean()),'length_score_spearman':float(spearmanr(d.words,d.score).statistic)}
 for key in ['judge_'+x for x in reason_patterns]:z[key+'_rate']=float(d[key].mean())
 summary.append(z)
pd.DataFrame(summary).to_csv(OUT/'checkpoint_task_summary.csv',index=False)
bins=pd.cut(df.words,[-1,15,30,60,120,float('inf')],labels=['0-15','16-30','31-60','61-120','121+']);df.assign(length_bin=bins).groupby(['step','task','length_bin'],observed=True).agg(n=('score','size'),mean_score=('score','mean')).reset_index().to_csv(OUT/'within_checkpoint_length_bins.csv',index=False)
endpoints=[]
for end in [225,276]:
 a=df[df.step==25].set_index(['sample_id','task']);b=df[df.step==end].set_index(['sample_id','task']).reindex(a.index);assert not b.score.isna().any()
 delta=(b.score-a.score).to_numpy();dlog=np.log1p(b.words.to_numpy())-np.log1p(a.words.to_numpy());dmarker=b.reply_like_marker.astype(float).to_numpy()-a.reply_like_marker.astype(float).to_numpy();task=pd.get_dummies(a.index.get_level_values('task'),drop_first=True,dtype=float).to_numpy();X=np.column_stack([np.ones(len(a)),dlog,dmarker,task]);coef=np.linalg.lstsq(X,delta,rcond=None)[0];resid=delta-X@coef;_,ui=np.unique(a.user_id,return_inverse=True);G=int(ui.max())+1;bread=np.linalg.pinv(X.T@X);u=np.zeros((G,X.shape[1]));np.add.at(u,ui,X*resid[:,None]);vc=(G/(G-1))*((len(a)-1)/(len(a)-X.shape[1]))*bread@(u.T@u)@bread;se=np.sqrt(np.maximum(0,np.diag(vc)))
 rng=np.random.default_rng(329);tot=np.bincount(ui,weights=delta);cnt=np.bincount(ui);w=rng.multinomial(G,np.full(G,1/G),size=2000);boot=(w@tot)/(w@cnt)
 item={'early_step':25,'late_step':end,'paired_outputs':len(a),'mean_score_change':float(delta.mean()),'mean_change_user_cluster_ci95':np.quantile(boot,[.025,.975]).tolist(),'delta_length_delta_score_spearman':float(spearmanr(dlog,delta).statistic),'descriptive_difference_regression':{'delta_log_words_coef':float(coef[1]),'coef_user_cluster_ci95':[float(coef[1]-1.96*se[1]),float(coef[1]+1.96*se[1])],'delta_reply_marker_coef':float(coef[2]),'reply_coef_user_cluster_ci95':[float(coef[2]-1.96*se[2]),float(coef[2]+1.96*se[2])],'r_squared':float(1-np.sum(resid**2)/np.sum((delta-delta.mean())**2)),'task_fixed_effects':True,'warning':'Associational model of score changes, not a causal attribution or proportion of mean decline explained.'}}
 endpoints.append(item)
# Deterministic audit examples, selected by feature strata; not estimates of true semantic-error prevalence.
for step in [25,225,276]:
 for task in ['belief','goal','emotion','communication']:
  d=df[(df.step==step)&(df.task==task)]
  strata={'low_long_reply':(d.score<=.1)&(d.words>60)&d.reply_like_marker,'low_long_other':(d.score<=.1)&(d.words>60)&~d.reply_like_marker,'high_long':(d.score>=.6)&(d.words>60),'low_short':(d.score<=.1)&(d.words<=30)}
  for name,mask in strata.items():
   subset=d[mask].sort_values('sample_id').head(2)
   for _,z in subset.iterrows():
    k=(z.target,z.sample_id,z.task);examples.append({'stratum':name,**z.to_dict(),**texts[k]})
(OUT/'stratified_examples.json').write_text(json.dumps(examples,indent=2,ensure_ascii=False)+'\n')
overall=[]
for step,d in df.groupby('step'):
 overall.append({'step':int(step),'n':len(d),'score':float(d.score.mean()),'words':float(d.words.mean()),'over15_rate':float(d.over15.mean()),'reply_marker_rate':float(d.reply_like_marker.mean()),'judgment_prefix_rate':float(d.judgment_prefix.mean()),'empty':int(d['empty'].sum()),'strict_format_rate':float(d.strict_format_valid.mean()),**{key+'_rate':float(d[key].mean()) for key in ['judge_'+x for x in reason_patterns]}})
report={'scope':'Existing24000 scored direct-state outputs only; no inference/model/Judge calls. All source hashes joined and validated.','word_count':'whitespace split; regex-based word-count sensitivity also recorded','reply_marker_definition':'Conservative prefix-only lexical proxy, not human labels and not a semantic classifier. First-person or second-person phrases can still be legitimate states.','judge_reason_limits':'Keyword mentions in the same Judge rationale are not independent adjudication or causal explanation; overlapping categories.','overall':overall,'endpoints':endpoints,'checkpoint_task_summary':summary,'official_checkpoint_direct_outputs_available':False,'limitations':['Length, task drift and checkpoint are correlated; observational associations do not identify causes.','Late short outputs are sparse: conditional comparisons have limited overlap.','Do not truncate/rewrite outputs and reuse old scores as counterfactual scores.','The15-word requirement is shared by all six native state prompts.','No claim of internal-state capability degradation; C is a protocol-specific consistency measurement.']}
(OUT/'attribution_results.json').write_text(json.dumps(report,indent=2)+'\n')
lines=['# Direct-state error attribution: offline observational analysis','',report['scope'],'','|Step|C mean|Mean words|Over15|Reply-prefix proxy|Strict format|','|---|---:|---:|---:|---:|---:|']
for z in overall:lines.append(f"|{z['step']}|{z['score']:.5f}|{z['words']:.1f}|{100*z['over15_rate']:.1f}%|{100*z['reply_marker_rate']:.1f}%|{100*z['strict_format_rate']:.1f}%|")
lines+=['','## Interpretation boundaries','',report['reply_marker_definition'],report['judge_reason_limits'],*['- '+s for s in report['limitations']],'','See attribution_results.json, within_checkpoint_length_bins.csv, per_output_features.csv and stratified_examples.json. Official-checkpoint direct-state comparison has not been run.']
(OUT/'ERROR_ATTRIBUTION.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({'overall':overall,'endpoints':endpoints,'examples':len(examples),'output_dir':str(OUT),'new_model_calls':0}))
