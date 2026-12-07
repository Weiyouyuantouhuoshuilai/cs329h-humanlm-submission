"""CPU audit of candidate training inputs, no generation or test access."""
from pathlib import Path
import json,time
from collections import Counter
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from humanlm_project.io import read_json,write_json
from humanlm_project.protocol import STATE_CONFIG,ASSETS,render_prompt
from humanlm_project.official_persona import format_persona
root=Path(__file__).resolve().parents[1]
cfg=read_json(root/"configs/gate_a.json")
tok=AutoTokenizer.from_pretrained(cfg["initial_model"],revision=cfg["initial_revision"],token=False)
counts=Counter();bad=[];maximum=0;rows=0;t0=time.monotonic()
for batch in pq.ParquetFile(root/"data/training/opinion-50p/train.parquet").iter_batches(batch_size=16):
    prompts=[];identities=[]
    for row in batch.to_pylist():
        extra=row["extra_info"];persona=format_persona(json.loads(extra["persona"]))
        for task in STATE_CONFIG:
            messages=[dict(m) for m in row["prompt"]]
            messages[0]["content"]=(ASSETS/f"sebvgcr_{task}.txt").read_text().strip().format(persona=persona)
            prompts.append(render_prompt(messages,task));identities.append((extra["index"],task))
        rows+=1
    encoded=tok(prompts,add_special_tokens=False,return_length=True,verbose=False)["length"]
    for (idx,task),length in zip(identities,encoded):
        counts[task]+=length>5120;maximum=max(maximum,length)
        if length>5120:bad.append({"index":idx,"task":task,"tokens":length})
    if rows%1024==0:print(rows,maximum,len(bad),flush=True)
write_json(root/"artifacts/training-bootstrap/input_length_audit.json",{
    "rows":rows,"tasks":rows*7,"limit":5120,"max_tokens":maximum,"overlength_by_task":dict(counts),
    "offenders":bad,"seconds":time.monotonic()-t0,"test_read":False,"filtering_applied":False})
print(json.dumps({"rows":rows,"max_tokens":maximum,"overlength_tasks":len(bad)}))
