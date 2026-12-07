"""Read-only CPU/mmap check of every exported tensor against saved native FSDP shards."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.nice(10)
import contextlib,json,time
from collections import Counter
from pathlib import Path
import torch
from safetensors import safe_open
from torch.distributed.tensor import DTensor
torch.set_num_threads(2)
ROOT=Path('/workspace/cs329h-runpod');RUN=Path('/workspace/humanlm-cache/runs/opinion-joint-276-runpod-20261128');native=RUN/'global_step_276/actor';export=RUN/'export_step_276'
if not (export/'model.safetensors.index.json').exists():
 candidates=list(export.rglob('model.safetensors.index.json'));assert len(candidates)==1,candidates;export=candidates[0].parent
index=json.loads((export/'model.safetensors.index.json').read_text())['weight_map'];started=time.monotonic()
shards=[torch.load(native/f'model_world_size_8_rank_{i}.pt',map_location='cpu',weights_only=False,mmap=True) for i in range(8)]
result={'checkpoint':276,'comparison':'Every HF tensor versus rank-ordered native shards cast to BF16 as pinned official merger does','cpu_only':True,'written_model_copies':0,'native_keys':len(shards[0]),'hf_keys':len(index),'keys_match_all_ranks':all(set(s)==set(index) for s in shards),'checked_tensors':0,'checked_rank_slices':0,'mismatches':[],'placements':{},'native_dtypes':{}}
placements=Counter();dtypes=Counter()
with contextlib.ExitStack() as stack:
 handles={f:stack.enter_context(safe_open(export/f,framework='pt',device='cpu')) for f in set(index.values())}
 for key,f in sorted(index.items()):
  target=handles[f].get_tensor(key);weights=[s[key] for s in shards]
  parts=[w._local_tensor if isinstance(w,DTensor) else w for w in weights];dtypes[str(parts[0].dtype)]+=1
  if isinstance(weights[0],DTensor):
   pl=tuple(weights[0].placements);assert len(pl)==1,(key,pl)
   placements[str(pl[0])]+=1
   assert all(tuple(w.placements)==pl for w in weights)
   if pl[0].is_replicate():
    matches=all(torch.equal(target,part.bfloat16()) for part in parts)
    result['checked_rank_slices']+=8
   elif pl[0].is_shard():
    dim=pl[0].dim;offset=0;matches=True
    for part in parts:
     n=part.shape[dim]
     if offset+n>target.shape[dim] or not torch.equal(target.narrow(dim,offset,n),part.bfloat16()):matches=False
     offset+=n;result['checked_rank_slices']+=1
    matches=matches and offset==target.shape[dim]
   else:raise RuntimeError(f'Unsupported placement {pl}')
  else:
   placements['plain_tensor_concat0']+=1;offset=0;matches=True
   for part in parts:
    n=part.shape[0];matches=matches and torch.equal(target.narrow(0,offset,n),part.bfloat16());offset+=n;result['checked_rank_slices']+=1
   matches=matches and offset==target.shape[0]
  result['checked_tensors']+=1
  if not matches:result['mismatches'].append(key)
  if result['checked_tensors']%100==0:print('CHECKED',result['checked_tensors'],flush=True)
result['placements']=dict(placements);result['native_dtypes']=dict(dtypes);result['elapsed_seconds']=time.monotonic()-started
out=ROOT/'analysis/output/runpod/rq1/training_adaptation_audit/export_weights276.json';out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
