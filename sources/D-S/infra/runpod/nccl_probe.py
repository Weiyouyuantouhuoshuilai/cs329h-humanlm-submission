"""Eight-rankNCCL smoke only; no model or API calls."""
import json,os,time
import torch
import torch.distributed as dist
from datetime import timedelta
rank=int(os.environ["LOCAL_RANK"]);torch.cuda.set_device(rank)
dist.init_process_group("nccl",timeout=timedelta(seconds=90))
x=torch.ones(1024*1024,device="cuda")*(rank+1)
dist.all_reduce(x);torch.cuda.synchronize()
if not torch.all(x==36):raise RuntimeError("NCCL reduction mismatch")
if rank==0:print(json.dumps({"nccl":"passed","ranks":8,"elements":x.numel()}),flush=True)
dist.destroy_process_group()
