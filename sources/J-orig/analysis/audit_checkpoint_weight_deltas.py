"""CPU-only weight-delta forensics. Not a training-step equivalence estimator."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.nice(10)
from pathlib import Path
import contextlib,json,math,time
import torch
from safetensors import safe_open
torch.set_num_threads(2)
ROOT=Path('/workspace/cs329h-runpod');OUT=ROOT/'analysis/output/runpod/rq1/historical_training_audit';RUN=Path('/workspace/humanlm-cache/runs/opinion-joint-276-runpod-20261128')
paths={'base':Path('/workspace/humanlm-cache/models/qwen3-8b'),'official175':Path('/workspace/humanlm-cache/models/official-humanlm-opinion-4065187'),**{'own'+str(s):RUN/('export_step_'+str(s)) for s in [25,75,125,175,276]}}
for name,path in list(paths.items()):
 if not (path/'model.safetensors.index.json').is_file():
  found=list(path.rglob('model.safetensors.index.json'));assert len(found)==1,(name,found);paths[name]=found[0].parent
indexes={name:json.loads((path/'model.safetensors.index.json').read_text())['weight_map'] for name,path in paths.items()}
assert all(set(x)==set(indexes['base']) for x in indexes.values())
result={'scope':'All399tensors from already-present checkpoints; read-only CPU; no generation/Judge calls','caveat':'Delta norms/cosines do not determine training steps, optimizer settings, quality or causality. Same named base may still have private initial changes.','models':{},'per_tensor':[]};agg={name:{'delta_sq':0.,'official_dot':0.,'elements':0,'changed_elements':0} for name in paths if name!='base'};base_sq=0.;t0=time.monotonic()
with contextlib.ExitStack() as stack:
 handles={name:{f:stack.enter_context(safe_open(path/f,framework='pt',device='cpu')) for f in set(indexes[name].values())} for name,path in paths.items()}
 for n,key in enumerate(sorted(indexes['base'])):
  slices={name:handles[name][indexes[name][key]].get_slice(key) for name in paths};shape=slices['base'].get_shape();assert all(sl.get_shape()==shape for sl in slices.values()),key
  row_width=math.prod(shape[1:]);step=max(1,2**20//max(1,row_width));partial={name:0. for name in agg}
  for lo in range(0,shape[0],step):
   hi=min(shape[0],lo+step);base=slices['base'][lo:hi].float();off=slices['official175'][lo:hi].float()-base;base_sq+=float(torch.sum(base.square(),dtype=torch.float64))
   for name in agg:
    delta=off if name=='official175' else slices[name][lo:hi].float()-base
    d2=float(torch.sum(delta.square(),dtype=torch.float64));agg[name]['delta_sq']+=d2;partial[name]+=d2;agg[name]['official_dot']+=float(torch.sum(delta*off,dtype=torch.float64));agg[name]['elements']+=delta.numel();agg[name]['changed_elements']+=int(torch.count_nonzero(delta))
  result['per_tensor'].append({'key':key,'delta_l2':{name:math.sqrt(v) for name,v in partial.items()}})
  if (n+1)%100==0:print('TENSORS',n+1,'SECONDS',time.monotonic()-t0,flush=True)
offnorm=math.sqrt(agg['official175']['delta_sq'])
for name,a in agg.items():
 norm=math.sqrt(a['delta_sq']);result['models'][name]={**a,'delta_l2':norm,'relative_to_base_l2':norm/math.sqrt(base_sq),'delta_norm_over_official':norm/offnorm,'delta_cosine_with_official':a['official_dot']/(norm*offnorm) if norm and offnorm else None,'changed_fraction':a['changed_elements']/a['elements']}
result['base_l2']=math.sqrt(base_sq);result['elapsed_seconds']=time.monotonic()-t0
(OUT/'weight_delta_comparison.json').write_text(json.dumps(result,indent=2)+'\n');print('DONE',json.dumps(result['models']),flush=True)
