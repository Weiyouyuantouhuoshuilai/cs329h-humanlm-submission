"""One-time transparent identity migration; preserve original data and decoding metadata."""
from pathlib import Path
from humanlm_project.io import read_jsonl, digest, canonical
from humanlm_project.inference import generation_for_task

root=Path(__file__).resolve().parents[1]
path=root/"artifacts/released-baseline-v1/generations.jsonl"
backup=path.with_name("generations.original-48-token-smoke.jsonl")
if not backup.exists():
    backup.write_bytes(path.read_bytes())
records=read_jsonl(path)
for record in records:
    if "original_cache_key" in record:
        continue
    record["original_cache_key"]=record["cache_key"]
    record["original_generation_config"]=record["generation"]
    record["generation"]=generation_for_task(record["generation"],record["task"])
    identity={k:record[k] for k in ("sample_id","row_hash","task","model","generation","protocol_hash","prompt")}
    record["cache_key"]=digest(identity)
    record["cache_identity_note"]="task-effective-v2; irrelevant other-task length excluded; original raw generation unchanged"
path.write_text("".join(canonical(r)+"\n" for r in records))
print("Preserved original smoke and normalized identities:",len(records))
