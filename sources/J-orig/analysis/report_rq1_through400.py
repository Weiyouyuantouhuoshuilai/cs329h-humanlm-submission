"""Offline fixed-panel RQ1 through400: paired cluster uncertainty, diagnostics and provenance. No model/Judge calls."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse,csv,hashlib,json,math,re,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t,pearsonr,spearmanr
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'evaluation')]
from humanlm_project.protocol import STATES
from humanlm_project.io import digest
from humanlm_project.official_judge import evaluation,group
OUT=ROOT/'analysis/output/runpod/rq1_through400';RUN=Path('/workspace/humanlm-cache/runs/opinion-stretch-550-runpod-20261129')
STEPS=[0,25,75,125,175,200,225,276,300,350,400];METRICS=['R',*['S_'+s for s in STATES],*['C_'+s for s in STATES],'S_mean','C_mean']
def read(p):return json.loads(Path(p).read_text())
def lines(p):return [json.loads(x) for x in Path(p).read_text().split('\n') if x.strip()]
def save(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def ci(v):
 v=np.asarray(v);v=v[np.isfinite(v)];return np.quantile(v,[.025,.975]).tolist() if len(v) else [None,None]
def safe_corr(x,y,rank=False):
 mask=np.isfinite(x)&np.isfinite(y)
 if mask.sum()<3 or np.std(x[mask])==0 or np.std(y[mask])==0:return None
 return float(spearmanr(x[mask],y[mask]).statistic if rank else pearsonr(x[mask],y[mask]).statistic)
def boot_corr(x,y,W):
 mask=np.isfinite(x)&np.isfinite(y);x=np.where(mask,x,0);y=np.where(mask,y,0);n=W@mask.astype(float);sx=W@x;sy=W@y
 with np.errstate(divide='ignore',invalid='ignore'):return (W@(x*y)-sx*sy/n)/np.sqrt((W@(x*x)-sx*sx/n)*(W@(y*y)-sy*sy/n))
def cluster_p(d,clusters):
 mask=np.isfinite(d);v=d[mask];g=clusters[mask];levels,ix=np.unique(g,return_inverse=True)
 if len(levels)<2:return None
 mu=v.mean();s=np.bincount(ix,weights=v-mu);se=np.sqrt(len(levels)/(len(levels)-1)*np.sum(s*s)/len(v)**2)
 return float(2*student_t.sf(abs(mu/se),len(levels)-1)) if se>0 else (1. if mu==0 else 0.)
def bh(values):
 p=np.asarray(values);order=np.argsort(p);v=p[order]*len(p)/np.arange(1,len(p)+1);v=np.minimum.accumulate(v[::-1])[::-1];out=np.empty(len(p));out[order]=np.minimum(v,1);return out.tolist()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--bootstrap',type=int,default=5000);a=ap.parse_args();OUT.mkdir(exist_ok=True)
 panel=read(ROOT/'data/validation_panel_500.json');ids=[x['sample_id'] for x in panel];idx={x:i for i,x in enumerate(ids)};assert len(idx)==500
 users=np.array([x['user_id'] for x in panel]);posts=np.array([x['post_id'] for x in panel]);_,ui=np.unique(users,return_inverse=True);_,pi=np.unique(posts,return_inverse=True)
 rng=np.random.default_rng(329);W=rng.multinomial(len(set(ui)),np.ones(len(set(ui)))/len(set(ui)),size=a.bootstrap)[:,ui].astype(float);P=rng.multinomial(len(set(pi)),np.ones(len(set(pi)))/len(set(pi)),size=a.bootstrap)[:,pi].astype(float)
 arrays={s:np.full((500,15),np.nan) for s in STEPS};old=pd.read_csv(ROOT/'analysis/output/runpod/rq1/rq1_per_sample.csv');assert len(old)==4000 and not old.duplicated(['target','sample_id']).any()
 for row in old.to_dict('records'):
  s=0 if row['target']=='base' else int(row['target'].split('_')[-1]);i=idx[row['sample_id']];assert str(row['user_id'])==str(users[i]) and str(row['post_id'])==str(posts[i])
  arrays[s][i,:13]=[row[k] for k in METRICS[:13]]
 originals=read(ROOT/'analysis/output/runpod/rq1/rq1_results.json')['trajectory']
 for row in originals:
  v=arrays[row['checkpoint_step']][:,METRICS.index(row['metric'])];assert np.isfinite(v).sum()==row['count'] and abs(np.nanmean(v)-row['mean'])<1e-12
 old_requests={}
 for task_group,path in [('R',ROOT/'artifacts/runpod-bootstrap/evaluations/checkpoint_276/generation_requests.jsonl'),('C',ROOT/'artifacts/rq1-direct-v1/base/generation_requests.jsonl')]:
  for q in lines(path):old_requests[(q['sample_id'],q['task'])]=q['prompt']
 audit={'old_means_reproduced':104,'new_scores_checked':0,'native_score_parse_mismatches':0,'prompt_identity_matches':{},'panel_identical':{},'technical_missing':{}}
 for s in [300,350,400]:
  d=RUN/'evaluations'/f'validation_{s}';manifest=read(d/'manifest.json');assert digest(read(d/'samples.json'))==digest(panel);audit['panel_identical'][str(s)]=True
  requests=lines(d/'generation_requests.jsonl');assert len(requests)==3500
  audit['prompt_identity_matches'][str(s)]=sum(q['prompt']==old_requests[(q['sample_id'],q['task'])] for q in requests);assert audit['prompt_identity_matches'][str(s)]==3500
  gens={g['cache_key']:g for g in lines(d/'generations.jsonl')};seen=set()
  for z in lines(d/'scores.jsonl'):
   key=(z['sample_id'],z['metric']);assert key not in seen;seen.add(key);g=gens[z['generation_key']]
   assert z['generation_sha256']==g['generation_sha256'] and z['model_identity']==manifest['model_identity'] and z['sample_id']==g['sample_id'];audit['new_scores_checked']+=1
   if z.get('raw_output'):
    parsed=group(z['raw_output'],1)[0]['score'] if z['metric'].startswith('direct_') else evaluation(z['raw_output'],z['metric'],STATES)
    actual={g['task']:parsed} if z['metric'].startswith('direct_') else parsed
    if actual!=z['scores']:audit['native_score_parse_mismatches']+=1
   i=idx[z['sample_id']]
   for k,v in z['scores'].items():m='R' if z['metric']=='response' else ('S_'+k if z['metric']=='response_states' else 'C_'+k);arrays[s][i,METRICS.index(m)]=v
  missing=lines(d/'missing.jsonl');audit['technical_missing'][str(s)]=len(missing);assert len(seen)+len(missing)==4000
  for name,z in read(d/'summary.json')['metrics'].items():
   key='R' if name=='response_alignment' else name.replace('response_state_','S_').replace('direct_state_','C_');v=arrays[s][:,METRICS.index(key)];assert len(v[np.isfinite(v)])==z['count'] and abs(np.nanmean(v)-z['mean'])<1e-12
 assert audit['native_score_parse_mismatches']==0
 for mat in arrays.values():mat[:,13]=mat[:,1:7].mean(axis=1);mat[:,14]=mat[:,7:13].mean(axis=1)
 ref=pd.read_csv(ROOT/'artifacts/opinion-joint-eight-bootstrap/evaluations/released_anchor/scores.anthropic.csv').set_index('sample_id').reindex(ids);author=np.full((500,15),np.nan);author[:,:7]=ref[['overall',*STATES]].to_numpy();author[:,13]=author[:,1:7].mean(axis=1)
 flags=pd.read_csv(ROOT/'analysis/output/runpod/rq1/historical_training_audit/fixed500_identity_flags.csv').set_index('sample_id').reindex(ids)['loses_target_history_marker'].to_numpy().astype(bool);assert flags.sum()==35
 summary=[];coverage=[];per_sample=[]
 for s,mat in [*arrays.items(),('author175',author)]:
  mask=np.isfinite(mat);numerator=W@np.nan_to_num(mat);denominator=W@mask.astype(float);postnum=P@np.nan_to_num(mat);postden=P@mask.astype(float)
  with np.errstate(divide='ignore',invalid='ignore'):boots=numerator/denominator;postboots=postnum/postden
  for j,k in enumerate(METRICS):
   n=int(mask[:,j].sum());summary.append({'step':s,'metric':k,'mean':float(np.nanmean(mat[:,j])) if n else None,'n':n,'missing':500-n,'user_ci95':ci(boots[:,j]),'post_ci95':ci(postboots[:,j])})
  if s!='author175':
   for i,x in enumerate(panel):per_sample.append({'step':s,'sample_id':ids[i],'user_id':users[i],'post_id':posts[i],'identity_history_affected':bool(flags[i]),**{k:float(mat[i,j]) if np.isfinite(mat[i,j]) else None for j,k in enumerate(METRICS)}})
 pd.DataFrame(per_sample).to_csv(OUT/'per_sample_0_400.csv',index=False);save(OUT/'input_audit.json',audit)
 contrasts=[]
 pairs=[(400,0),(400,25),(400,125),(400,175),(400,225),(400,276),(400,300),(400,350),(125,0),(25,0),(276,0),(276,25),('author175',175),('author175',400)]
 for late,early in pairs:
  diff=(author if late=='author175' else arrays[late])-arrays[early];valid=np.isfinite(diff)
  with np.errstate(divide='ignore',invalid='ignore'):bb=(W@np.nan_to_num(diff))/(W@valid.astype(float));pp=(P@np.nan_to_num(diff))/(P@valid.astype(float))
  for j,k in enumerate(METRICS):
   d=diff[:,j];v=d[np.isfinite(d)]
   if not len(v):continue
   contrasts.append({'late':late,'early':early,'metric':k,'n':len(v),'mean_difference':float(v.mean()),'user_ci95':ci(bb[:,j]),'post_ci95':ci(pp[:,j]),'p_user_cluster_t':cluster_p(d,users),'p_post_cluster_t':cluster_p(d,posts),'improved_fraction':float((v>0).mean()),'worsened_fraction':float((v<0).mean()),'tie_fraction':float((v==0).mean())})
 family=[z for z in contrasts if z['late']==400 and z['early']==0 and z['metric'].startswith(('S_','C_')) and not z['metric'].endswith('_mean')]
 for z,q in zip(family,bh([z['p_user_cluster_t'] for z in family])):z['endpoint12_BH_q_user']=q
 correlations=[]
 for s,mat in arrays.items():
  for dim in STATES:
   for first,second in [('R','S_'+dim),('R','C_'+dim),('S_'+dim,'C_'+dim)]:
    x,y=mat[:,METRICS.index(first)],mat[:,METRICS.index(second)];mask=np.isfinite(x)&np.isfinite(y)
    row={'step':s,'first':first,'second':second,'n':int(mask.sum()),'pearson':safe_corr(x,y),'spearman':safe_corr(x,y,True)}
    if s in [0,125,276,400]:row.update(user_ci95=ci(boot_corr(x,y,W)),post_ci95=ci(boot_corr(x,y,P)))
    correlations.append(row)
 delta_corr=[]
 for early in [0,25,125,276]:
  diff=arrays[400]-arrays[early]
  for k in [*METRICS[1:13],'S_mean','C_mean']:
   x,y=diff[:,0],diff[:,METRICS.index(k)];delta_corr.append({'late':400,'early':early,'metric':k,'n':int((np.isfinite(x)&np.isfinite(y)).sum()),'pearson_delta':safe_corr(x,y),'spearman_delta':safe_corr(x,y,True),'user_ci95':ci(boot_corr(x,y,W)),'post_ci95':ci(boot_corr(x,y,P))})
 sensitivity=[]
 for label,sub in [('all500',np.ones(500,dtype=bool)),('history_unaffected465',~flags),('history_affected35',flags)]:
  for s,mat in arrays.items():
   for k in ['R','S_mean','C_mean']:
    v=mat[sub,METRICS.index(k)];v=v[np.isfinite(v)];sensitivity.append({'stratum':label,'step':s,'metric':k,'n':len(v),'mean':float(v.mean())})
 sensitivity_differences=[]
 for early in [0,25,125,276]:
  for k in ['R','S_mean','C_mean']:
   d=(arrays[400]-arrays[early])[:,METRICS.index(k)];d[flags]=np.nan;mask=np.isfinite(d)
   with np.errstate(divide='ignore',invalid='ignore'):b=(W@np.nan_to_num(d))/(W@mask.astype(float));p=(P@np.nan_to_num(d))/(P@mask.astype(float))
   sensitivity_differences.append({'late':400,'early':early,'metric':k,'n':int(mask.sum()),'mean_difference':float(np.nanmean(d)),'user_ci95':ci(b),'post_ci95':ci(p)})
 cross=[]
 for early in [0,25,125,276]:
  delta=arrays[400]-arrays[early];r,c=delta[:,0],delta[:,14];mask=np.isfinite(r)&np.isfinite(c);cross.append({'early':early,'late':400,'n':int(mask.sum()),'R_up_C_down':int(((r>0)&(c<0)&mask).sum()),'R_up_C_up':int(((r>0)&(c>0)&mask).sum()),'R_down_C_down':int(((r<0)&(c<0)&mask).sum()),'R_down_C_up':int(((r<0)&(c>0)&mask).sum()),'ties_any':int((((r==0)|(c==0))&mask).sum())})
 # Original style features are retained verbatim; new nodes use the identical prefix proxies.
 features=pd.read_csv(ROOT/'analysis/output/runpod/rq1/error_attribution/per_output_features.csv');extra=[]
 judgment=re.compile(r'^\s*(?:NTA|YTA|NAH|ESH|INFO)\b',re.I);advice=re.compile(r'^\s*(?:you\s+(?:are|should|need|can|have|did|don.t|deserve|must)|i\s+(?:agree|completely\s+agree|think\s+you)|it.s\s+(?:okay|understandable)\s+(?:to|that)|thank\s+you\s+for)\b',re.I)
 for s in [300,350,400]:
  for g in lines(RUN/'evaluations'/f'validation_{s}'/'generations.jsonl'):
   if g['task']=='response':continue
   i=idx[g['sample_id']];text=g['parsed']['value'];extra.append({'target':f'checkpoint_{s}','step':s,'sample_id':g['sample_id'],'user_id':users[i],'post_id':posts[i],'task':g['task'],'score':arrays[s][i,METRICS.index('C_'+g['task'])],'words':len(text.split()),'over15':len(text.split())>15,'tokens':g['output_tokens'],'finish_reason':g['finish_reason'],'strict_format_valid':g['parsed']['strict_format_valid'],'empty':not bool(text.strip()),'judgment_prefix':bool(judgment.search(text)),'reply_prefix':bool(advice.search(text)),'reply_like_marker':bool(judgment.search(text) or advice.search(text))})
 features=pd.concat([features,pd.DataFrame(extra)],ignore_index=True);assert len(features)==33000;features.to_csv(OUT/'direct_output_features_0_400.csv',index=False)
 style=[]
 for s,d in features.groupby('step'):
  style.append({'step':int(s),'outputs':len(d),'mean_words':float(d.words.mean()),'median_words':float(d.words.median()),'over15_rate':float(d.over15.mean()),'strict_format_rate':float(d.strict_format_valid.mean()),'empty':int(d['empty'].sum()),'length_finish_count':int((d.finish_reason=='length').sum()),'reply_marker_rate':float(d.reply_like_marker.mean()),'score_length_spearman':safe_corr(d.score.to_numpy(),d.words.to_numpy(),True)})
 report={'scope':'Frozen same500 validation panel: one trajectory Base0 through400; author release is a separate response-only reference','bootstrap_replicates':a.bootstrap,'seed':329,'users':len(set(ui)),'posts':len(set(pi)),'sample_count':500,'steps':STEPS,'metrics':METRICS,'macro_definition':'Per-example unweighted six-dimension mean only if all six scores exist; pairwise complete-case differences. Different from macro of separately available dimension means at350/400.','no_new_model_calls':True,'no_new_judge_calls':True,'input_audit':audit,'trajectory':summary,'contrasts':contrasts,'correlations':correlations,'delta_correlations':delta_corr,'identity_strata_trajectory':sensitivity,'identity_unaffected_differences':sensitivity_differences,'quadrant_counts':cross,'style':style,'between_checkpoint_macro_correlation_descriptive_only':safe_corr(np.array([np.nanmean(arrays[s][:,0]) for s in STEPS]),np.array([np.nanmean(arrays[s][:,14]) for s in STEPS])),'limits':['Observed trajectories on current defective raw-ID mapping, not a corrected official replication or causal finding.','Shared response/Judge/reference sources can induce R/S/C association.','Bootstrap intervals condition on this fixed panel and one trained trajectory; they do not cover generation/Judge noise or independent-seed variation.','User clusters primary; only20post clusters as sensitivity, not a full two-way-cluster solution.','Step125/25 peaks are observed post-hoc; peak-to-late contrasts are exploratory.','Endpoint BH correction covers12dimension deltas vsBase; primaryR and descriptive macros kept separate.']}
 supplement(report,arrays,W,P,users,posts)
 save(OUT/'rq1_through400_results.json',report)
 for name,rows in [('trajectory',summary),('paired_differences',contrasts),('correlations',correlations),('delta_correlations',delta_corr),('identity_sensitivity',sensitivity),('style',style)]:pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
 plot(report,arrays,flags)
 print(json.dumps({'status':'complete','output':str(OUT),'metric_cells':len(summary),'contrasts':len(contrasts),'scores_audited':audit['new_scores_checked'],'parse_mismatches':audit['native_score_parse_mismatches'],'judge_calls':0}),flush=True)

def plot(report,arrays,flags):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.lines import Line2D
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.dpi':180})
 colors={'R':'#2563eb','S_mean':'#059669','C_mean':'#9333ea'}
 lookup={(z['step'],z['metric']):z for z in report['trajectory']}
 fig,ax=plt.subplots(figsize=(10.5,5.3))
 for metric,label in [('R','R: response alignment'),('S_mean','S: states reflected in response (6D mean)'),('C_mean','C: directly predicted states (6D mean)')]:
  z=[lookup[s,metric] for s in STEPS];y=np.array([x['mean'] for x in z]);lo=np.array([x['user_ci95'][0] for x in z]);hi=np.array([x['user_ci95'][1] for x in z]);ax.plot(STEPS,y,'o-',color=colors[metric],label=label,lw=2,markersize=4);ax.fill_between(STEPS,lo,hi,color=colors[metric],alpha=.09)
 ax.axvline(276,color='#94a3b8',ls=':',lw=1);ax.axvspan(276,405,color='#f59e0b',alpha=.04);ax.axhline(lookup['author175','R']['mean'],color='#64748b',ls='--',lw=1,label='Released author model: R reference (separate run)');ax.set(xlabel='Global training step',ylabel='Alignment score',xlim=(-5,405),ylim=(.08,.39),title='RQ1: three distinct measurements on the same fixed500 panel');ax.legend(loc='lower left',fontsize=8);ax.text(.01,-.22,'Shading: pointwise95% user-cluster bootstrap intervals. One training trajectory; current identity mapping.\nS/C summaries require all six scores per example; their absolute scales are not interchangeable.',transform=ax.transAxes,fontsize=8,color='#475569');fig.subplots_adjust(bottom=.25);fig.savefig(OUT/'rq1_trajectories_0_400.png',bbox_inches='tight');plt.close(fig)
 fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True,sharey=True)
 for ax,dim in zip(axes.flat,STATES):
  for prefix,label,color in [('S_','Reflected S','#059669'),('C_','Direct C','#9333ea')]:
   z=[lookup[s,prefix+dim] for s in STEPS];ax.plot(STEPS,[x['mean'] for x in z],'o-',color=color,label=label,markersize=3,lw=1.8)
  ax.set_title(dim.capitalize());ax.set_ylim(0,.52);ax.axvline(276,color='#94a3b8',ls=':',lw=.8);ax.grid(axis='y',alpha=.15)
 axes[0,0].legend(fontsize=8);fig.supxlabel('Global training step');fig.supylabel('Alignment score');fig.suptitle('State-wise trajectories: response-reflected versus separately elicited states',y=1.01);fig.tight_layout();fig.savefig(OUT/'rq1_six_dimensions_0_400.png',bbox_inches='tight');plt.close(fig)
 rows=[z for z in report['contrasts'] if z['late']==400 and z['early']==0 and z['metric'] not in ['S_mean','C_mean']];fig,ax=plt.subplots(figsize=(10,7))
 for i,z in enumerate(rows):
  color='#2563eb' if z['metric']=='R' else '#059669' if z['metric'].startswith('S_') else '#9333ea';y=len(rows)-1-i;ax.plot(z['post_ci95'],[y,y],color='#cbd5e1',lw=7,solid_capstyle='round');ax.plot(z['user_ci95'],[y,y],color=color,lw=2);ax.scatter(z['mean_difference'],y,color=color,s=28,zorder=4)
 ax.axvline(0,color='#64748b',lw=1,ls='--');ax.set_yticks(range(len(rows)),[z['metric'] for z in reversed(rows)]);ax.set_xlabel('Paired mean change: step400 minus Base');ax.set_title('Endpoint changes with paired clustering uncertainty');ax.legend(handles=[Line2D([0],[0],color='#059669',lw=2,label='95% user-cluster interval'),Line2D([0],[0],color='#cbd5e1',lw=7,label='95% post-cluster sensitivity interval')],loc='lower left',fontsize=8);fig.tight_layout();fig.savefig(OUT/'rq1_endpoint_paired_changes.png',bbox_inches='tight');plt.close(fig)
 mat=np.array([[next(z['pearson'] for z in report['correlations'] if z['step']==400 and z['first']==a and z['second']==b) for a,b in [('R','S_'+dim),('R','C_'+dim),('S_'+dim,'C_'+dim)]] for dim in STATES]);fig,ax=plt.subplots(figsize=(7.5,5.3));im=ax.imshow(mat,vmin=-1,vmax=1,cmap='RdBu_r',aspect='auto')
 for i in range(6):
  for j in range(3):ax.text(j,i,f'{mat[i,j]:.3f}',ha='center',va='center',color='white' if abs(mat[i,j])>.65 else '#0f172a')
 ax.set_xticks(range(3),['R vs reflected S','R vs direct C','Reflected S vs C']);ax.set_yticks(range(6),[s.capitalize() for s in STATES]);ax.set_title('Within-example Pearson correlations at step400');fig.colorbar(im,ax=ax,label='Pearson r');fig.text(.03,-.04,'Pairwise-complete samples. Shared reply/reference/Judge sources can induce association. No causal interpretation.',fontsize=8);fig.tight_layout();fig.savefig(OUT/'rq1_correlations_step400.png',bbox_inches='tight');plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(11,4.5))
 for ax,key,label in zip(axes,['R','C_mean'],['Response alignment R','Direct-state C mean']):
  for stratum,name,style in [('all500','All500','o-'),('history_unaffected465','465without detected lost-history markers','s--')]:
   z=[next(x for x in report['identity_strata_trajectory'] if x['stratum']==stratum and x['step']==s and x['metric']==key) for s in STEPS];ax.plot(STEPS,[x['mean'] for x in z],style,label=name,markersize=3)
  ax.set_title(label);ax.set_xlabel('Global training step');ax.grid(axis='y',alpha=.15)
 axes[0].set_ylabel('Alignment');axes[0].legend(fontsize=7);fig.suptitle('Evaluation-history sensitivity: removing35flagged validation examples');fig.text(.04,-.02,'This does not remove the impact of affected training inputs or constitute a repaired-training experiment.',fontsize=8);fig.tight_layout();fig.savefig(OUT/'rq1_identity_sensitivity.png',bbox_inches='tight');plt.close(fig)

def supplement(report,arrays,W,P,users,posts):
 def holm(p):
  p=np.asarray(p);order=np.argsort(p);v=np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p))));z=np.empty(len(p));z[order]=np.minimum(v,1);return z.tolist()
 macro=[];mat=arrays[400]
 for aa,bb in [('R','S_mean'),('R','C_mean'),('S_mean','C_mean')]:
  x,y=mat[:,METRICS.index(aa)],mat[:,METRICS.index(bb)];macro.append({'first':aa,'second':bb,'n':int((np.isfinite(x)&np.isfinite(y)).sum()),'pearson':safe_corr(x,y),'spearman':safe_corr(x,y,True),'user_ci95':ci(boot_corr(x,y,W)),'post_ci95':ci(boot_corr(x,y,P))})
 common=np.isfinite(mat[:,[0,13,14]]).all(axis=1);r=np.where(common,mat[:,0],np.nan);ss=np.where(common,mat[:,13],np.nan);cc=np.where(common,mat[:,14],np.nan);difference=boot_corr(r,cc,W)-boot_corr(r,ss,W)
 report['macro_correlations400']=macro;report['correlation_ranking_common_samples']={'n':int(common.sum()),'r_R_C':safe_corr(r,cc),'r_R_S':safe_corr(r,ss),'difference':safe_corr(r,cc)-safe_corr(r,ss),'user_ci95':ci(difference)}
 tests=[]
 for early in [s for s in STEPS if s not in [0,400]]:
  d=arrays[400][:,0]-arrays[early][:,0];tests.append({'late':400,'early':early,'mean_difference':float(d.mean()),'p_user_cluster':cluster_p(d,users)})
 for z,q in zip(tests,holm([z['p_user_cluster'] for z in tests])):z['holm_p_all9_prior_checkpoints']=q
 report['response_decline_multiplicity']=tests
 gains=[]
 for late in STEPS[1:]:
  d=arrays[late][:,0]-arrays[0][:,0];gains.append({'late':late,'early':0,'mean_difference':float(d.mean()),'p_user_cluster':cluster_p(d,users)})
 for z,q in zip(gains,holm([z['p_user_cluster'] for z in gains])):z['holm_p_all10_checkpoints_vsBase']=q
 report['response_gain_multiplicity']=gains
 bounds=[]
 for step in [0,400]:
  for prefix in ['S_','C_']:
   a=arrays[step][:,1:7] if prefix=='S_' else arrays[step][:,7:13];missing=int((~np.isfinite(a)).sum());low=float(np.nansum(a)/3000);bounds.append({'step':step,'metric':prefix+'mean','missing_scalar_slots':missing,'lower_bound_all500':low,'upper_bound_all500':low+missing/3000,'interpretation':'Identification bounds using score range[0,1], not imputed or reported point scores'})
 report['missing_score_bounds']=bounds

if __name__=='__main__':main()
