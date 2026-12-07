"""One native validation input GPU forward on an exported training checkpoint."""
import argparse,os,time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from omegaconf import OmegaConf
from recipe.humanlm.state_dataset import StateDataset
from .io import read_json,write_json,digest
p=argparse.ArgumentParser();p.add_argument("--run-dir",required=True);p.add_argument("--step",type=int,required=True);a=p.parse_args()
os.chdir("/workspace/verl");out=Path(a.run_dir);target=out/f"export_step_{a.step}";start=time.monotonic()
cfg=read_json(out/"resolved_continuation.json");repair=read_json(out/"tokenizer_metadata_repair.json")
tok=AutoTokenizer.from_pretrained(target,local_files_only=True)
assert tok.chat_template==Path(cfg["actor_rollout_ref"]["model"]["custom_chat_template"]).read_text()
ds=StateDataset(["/cache/data/opinion-50p/val.parquet"],tok,OmegaConf.create(cfg["data"]))
row=ds[0];ids=row["raw_prompt_ids"]
assert digest(ids)==repair["expected_token_ids_sha256"]
model=AutoModelForCausalLM.from_pretrained(target,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation="sdpa").eval().to("cuda:0")
t=torch.tensor([ids],device="cuda:0")
with torch.inference_mode():logits=model(input_ids=t,attention_mask=torch.ones_like(t),use_cache=False,logits_to_keep=1).logits[0,-1].float()
assert torch.isfinite(logits).all()
result={"step":a.step,"status":"passed","device":"cuda:0","input_tokens":len(ids),"native_input_parity":True,"finite_logits":True,"seconds":time.monotonic()-start,"greedy_next_token_id":int(logits.argmax()),"scope":"Native forward only; full generation evaluated separately by official trainer"}
write_json(out/f"native_gpu_forward_step_{a.step}.json",result);print({k:v for k,v in result.items() if k!="greedy_next_token_id"},flush=True)
