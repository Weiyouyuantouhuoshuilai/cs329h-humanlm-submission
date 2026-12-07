"""Exploratory fixed-panel RQ1 analysis. Reads Pod-local artifacts; no model/API calls."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'evaluation')]
from humanlm_project.protocol import STATES
from humanlm_project.io import read_json,write_json,digest
from joint_runtime import read_jsonl
BASE=ROOT/'artifacts/runpod-bootstrap/evaluations';DIRECT=ROOT/'artifacts/rq1-direct-v1'
def interval(values):
 values=np.asarray(values);values=values[np.isfinite(values)];return np.quantile(values,[.025,.975]).tolist() if len(values) else [None,None]
def corr(x,y,w=None):
 mask=np.isfinite(x)&np.isfinite(y);xx=np.where(mask,x,0.);yy=np.where(mask,y,0.)
 if w is None:
  if mask.sum()<3 or np.std(x[mask])==0 or np.std(y[mask])==0:return None
  return float(np.corrcoef(x[mask],y[mask])[0,1])
 mass=w@mask.astype(float);sx=w@xx;sy=w@yy;sxx=w@(xx*xx);syy=w@(yy*yy);sxy=w@(xx*yy)
 with np.errstate(divide='ignore',invalid='ignore'):
  return (sxy-sx*sy/mass)/np.sqrt((sxx-sx*sx/mass)*(syy-sy*sy/mass))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--bootstrap',type=int,default=2000);a=ap.parse_args()
 panel=read_json(ROOT/'data/validation_panel_500.json');ids=[s['sample_id'] for s in panel];index={sid:i for i,sid in enumerate(ids)};assert len(index)==500
 cfg=read_json(ROOT/'configs/runpod/opinion_joint.json');assert digest(panel)==cfg['validation_panel_sha256']
 _,users=np.unique([s['user_id'] for s in panel],return_inverse=True);u=int(users.max())+1
 rng=np.random.default_rng(329);weights=rng.multinomial(u,np.full(u,1/u),size=a.bootstrap)[:,users].astype(float)
 _,posts=np.unique([s['post_id'] for s in panel],return_inverse=True);npst=int(posts.max())+1;post_weights=rng.multinomial(npst,np.full(npst,1/npst),size=a.bootstrap)[:,posts].astype(float)
 arrays={};coverage=[]
 for step in [25,75,125,175,200,225,276]:
  target=f'checkpoint_{step}';d=BASE/target;m=read_json(d/'manifest.json');assert m['sample_ids']==ids
  gg={g['cache_key']:g for g in read_jsonl(d/'generations.jsonl')};x={key:np.full(500,np.nan) for key in ['R',*[f'S_{s}' for s in STATES],*[f'C_{s}' for s in STATES]]}
  accepted=set()
  for z in read_jsonl(d/'scores.anthropic.jsonl'):
   g=gg.get(z['generation_key'])
   if not g or g.get('generation_sha256')!=z['generation_sha256'] or z['model_identity']!=m['model_identity'] or z['sample_id'] not in index:continue
   identity=(z['sample_id'],z['metric'])
   if identity in accepted:continue
   accepted.add(identity);i=index[z['sample_id']]
   for dim,value in z['scores'].items():x['R' if dim=='response' else f'S_{dim}'][i]=value
  arrays[target]=x
 base_frame=pd.read_csv(ROOT/'artifacts/opinion-joint-eight-bootstrap/evaluations/base_step0/scores.anthropic.csv').set_index('sample_id').reindex(ids)
 assert len(base_frame)==500 and base_frame['overall'].notna().sum()==500
 arrays={'base':{'R':base_frame['overall'].to_numpy(),**{'S_'+s:base_frame[s].to_numpy() for s in STATES},**{'C_'+s:np.full(500,np.nan) for s in STATES}},**arrays}
 direct=read_jsonl(DIRECT/'scoring/scores.jsonl');seen=set()
 for z in direct:
  if z['target'] not in arrays or z.get('status')!='ok':continue
  identity=(z['target'],z['sample_id'],z['task'])
  if identity in seen:continue
  seen.add(identity);arrays[z['target']]['C_'+z['task']][index[z['sample_id']]]=z['score']
 correlations=[];trajectory=[];sample_rows=[]
 for target,x in arrays.items():
  step=0 if target=='base' else int(target.split('_')[-1])
  for key,values in x.items():
   mask=np.isfinite(values);n=int(mask.sum());means=(weights@np.where(mask,values,0.))/(weights@mask.astype(float)) if n else []
   trajectory.append({'target':target,'checkpoint_step':step,'metric':key,'mean':float(values[mask].mean()) if n else None,'count':n,'missing':500-n,'user_cluster_mean_ci95':interval(means),'post_cluster_mean_ci95':interval((post_weights@np.where(mask,values,0.))/(post_weights@mask.astype(float))) if n else [None,None]})
  for dim in STATES:
   for first,second in [('R','S_'+dim),('R','C_'+dim),('S_'+dim,'C_'+dim)]:
    xx=x[first];yy=x[second];mask=np.isfinite(xx)&np.isfinite(yy);n=int(mask.sum())
    if n<3:continue
    ranked_x=pd.Series(xx[mask]).rank(method='average').to_numpy();ranked_y=pd.Series(yy[mask]).rank(method='average').to_numpy()
    correlations.append({'target':target,'checkpoint_step':step,'first':first,'second':second,'paired_count':n,'pearson':corr(xx,yy),'pearson_user_cluster_ci95':interval(corr(xx,yy,weights)),'pearson_post_cluster_ci95':interval(corr(xx,yy,post_weights)),'spearman':corr(ranked_x,ranked_y)})
  for i,sample in enumerate(panel):sample_rows.append({'target':target,'checkpoint_step':step,'sample_id':sample['sample_id'],'user_id':sample['user_id'],'post_id':sample['post_id'],**{k:float(v[i]) if np.isfinite(v[i]) else None for k,v in x.items()}})
 out=ROOT/'analysis/output/runpod/rq1';out.mkdir(parents=True,exist_ok=True)
 # The original full panel stays500 even when an individual metric is missing.
 result={'status':'partial_direct_scoring' if not (DIRECT/'scoring/complete.json').exists() else 'final_with_reported_missing','response_alignment':'R','response_reflected_state_alignment':'S_dimension','direct_state_consistency':'C_dimension','bootstrap':a.bootstrap,'user_clusters':u,'post_clusters':npst,'panel_samples':500,'correlations':correlations,'trajectory':trajectory,'limits':['Exploratory associations; no causal mediation or error decomposition.','Consistency with observed human replies is not psychological ground-truth accuracy.','Intervals are conditional on this fixed panel; user-cluster resampling; no independent training seeds.','Technical failures remain missing. Empty model outputs follow official zero policy.','Partial direct scores are progress-only; do not compare checkpoints before scoring finishes.']}
 write_json(out/'rq1_results.json',result)
 for name,rows in [('rq1_trajectory',trajectory),('rq1_correlations',correlations),('rq1_per_sample',sample_rows)]:
  with (out/(name+'.csv')).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 lines=['# RQ1 exploratory analysis', '', 'Status: '+result['status'], '', 'R = response alignment; S = states reflected in that response; C = separately predicted direct-state consistency.', '', 'All comparisons use the same500 validation examples. Direct-score partial results are not checkpoint conclusions.', '', '## Available response-state associations', '', '|Step|Dimension|Paired n|Pearson|Spearman|','|---|---|---|---|---|']
 for z in correlations:
  if z['first']=='R' and z['second'].startswith('S_'):lines.append(f"|{z['checkpoint_step']}|{z['second'][2:]}|{z['paired_count']}|{z['pearson']:.3f}|{z['spearman']:.3f}|")
 lines+=['','## Interpretation limits','']+['- '+s for s in result['limits']]
 (out/'RQ1_RESULTS.md').write_text('\n'.join(lines)+'\n')
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True,sharey=True)
 for ax,dim in zip(axes.flat,STATES):
  for key,label in [('S_'+dim,'State reflected in response'),('C_'+dim,'Direct state consistency')]:
   vals=[z for z in trajectory if z['metric']==key and z['count']>=490]
   if vals:ax.plot([z['checkpoint_step'] for z in vals],[z['mean'] for z in vals],marker='o',label=label)
  ax.set_title(dim);ax.set_xlabel('Checkpoint step');ax.set_ylim(0,1);ax.grid(alpha=.2)
 axes[0,0].legend(fontsize=8);fig.suptitle('RQ1 fixed500: separate response-state and direct-state measures');fig.tight_layout();fig.savefig(out/'rq1_state_trajectories.png',dpi=180);plt.close(fig)
 print(json.dumps({'status':result['status'],'correlations':len(correlations),'trajectory_rows':len(trajectory),'sample_rows':len(sample_rows),'output':str(out)}))
if __name__=='__main__':main()
