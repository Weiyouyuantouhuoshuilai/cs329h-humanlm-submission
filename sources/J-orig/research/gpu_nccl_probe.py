"""Selected-world-size NCCL probe; only invoked by authorized Pod preflight."""
import json,os
from datetime import timedelta
import torch
import torch.distributed as dist
rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE']);torch.cuda.set_device(rank)
dist.init_process_group('nccl',timeout=timedelta(seconds=90))
try:
 x=torch.ones(1024*1024,device=f'cuda:{rank}')*(rank+1)
 dist.all_reduce(x);torch.cuda.synchronize()
 if not torch.all(x==world*(world+1)//2):raise RuntimeError('NCCL reduction mismatch')
 if rank==0:print(json.dumps({'nccl':'passed','ranks':world,'elements':x.numel(),'visible_devices':os.environ['CUDA_VISIBLE_DEVICES']}),flush=True)
finally:dist.destroy_process_group()
