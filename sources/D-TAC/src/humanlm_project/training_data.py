"""Pinned upstream mapper; never loads test."""
import argparse,ast,contextlib,datetime,hashlib,io,json,os
from pathlib import Path
from .io import read_json,write_json,digest
from .identity_mode import canonicalize_target_authors,identity_fingerprint
ROOT=Path(__file__).resolve().parents[2]
RECIPE=Path(os.environ["HUMANLM_RECIPE_SOURCE"]) if os.environ.get("HUMANLM_RECIPE_SOURCE") else ROOT/"external/humanlm/humanlm"
if not RECIPE.is_dir():RECIPE=ROOT/"external/humanlm/humanlm_train/verl-recipe-humanlm/humanlm"
def upstream_mapper():
    tree=ast.parse((RECIPE/"process_dataset.py").read_text())
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in {"format_persona","is_valid_persona_json","DatasetMapper","RedditMapper"}]
    ns={"json":json,"datetime":datetime,"hashlib":hashlib}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),"<pinned-upstream>","exec"),ns)
    mapper=ns["RedditMapper"]("Reddit",False,(RECIPE/"system_prompts/sebvgcr_response.txt").read_text().strip(),"reddit","response",None)
    mapper.field_dropout_prob=mapper.item_dropout_prob=0.0;ns["mapper"]=mapper
    return mapper,ns["is_valid_persona_json"]
def normalize(row):
    row=dict(row)
    for key in ("persona","prompt","metadata"):
        if isinstance(row[key],str):row[key]=json.loads(row[key])
    for msg in row["prompt"]:
        if isinstance(msg["metadata"],str):msg["metadata"]=json.loads(msg["metadata"])
    return row
def prepare(percent=50):
    """Prepare the raw benchmark split with the pinned upstream mapper and training prompt assets."""
    import datasets
    import pyarrow as pa
    import pyarrow.parquet as pq
    if percent not in (50,100):raise ValueError("Only50/100-percent candidates")
    source=read_json(ROOT/"data/train_cache_manifest.json")
    raw=datasets.Dataset.from_parquet([x["cache_path"] for x in source["files"]])
    chosen=raw.shuffle(seed=42).select(range(len(raw)*percent//100)) if percent!=100 else raw
    mapper,valid=upstream_mapper();fn=mapper.make_map_fn("train")
    records=[];selected=[];rejected=[]
    for i,row in enumerate(chosen):
        row=normalize(row)
        with contextlib.redirect_stdout(io.StringIO()):
            keep=valid(row["persona"]) if isinstance(row["persona"],dict) else True
        if not keep:
            rejected.append({"selected_index":i,"row_hash":digest(row),"reason":"persona_items_lt10"});continue
        records.append(fn(canonicalize_target_authors(row,split="train"),i))
        selected.append({"selected_index":i,"row_hash":digest(row),"post_id":row["post_id"],"user_id":row["user_id"]})
    out=ROOT/f"data/training/opinion-{percent}p";out.mkdir(parents=True,exist_ok=True)
    pq.write_table(pa.Table.from_pylist(records),out/"train.parquet")
    val=read_json(ROOT/"data/validation_panel_500.json")
    val_fn=mapper.make_map_fn("val")
    mapped=[val_fn(canonicalize_target_authors(normalize(s),split="evaluation"),i) for i,s in enumerate(val)]
    pq.write_table(pa.Table.from_pylist(mapped[:3]),out/"val.parquet")
    pq.write_table(pa.Table.from_pylist(mapped),out/"validation500.parquet")
    count=len(records);expanded=count*7;batches=expanded//32
    manifest={"identity":identity_fingerprint(),"status":"preprocessed_candidate_not_author_training_provenance","source":source["dataset"],
        "raw_train_rows":len(raw),"subset_percent":percent,"subset_seed":42,"selected_before_persona_filter":len(chosen),
        "accepted_rows":count,"rejected_rows":len(rejected),"task_count":7,"expanded_tasks":expanded,
        "conditional_batches_per_epoch_batch32_drop_last":batches,"conditional_rollouts_per_epoch_group4":batches*32*4,
        "scope_caveat":"Conditional StateDataset expansion, not author total steps. Prompt-length/runtime loader audit pending.",
        "prompt_length_filter_applied":False,"test_accessed":False,"validation_panel_manifest_sha256":digest(read_json(ROOT/"configs/validation_manifest.json")),
        "selected":selected,"rejected":rejected,"upstream_mapper_sha256":hashlib.sha256((RECIPE/"process_dataset.py").read_bytes()).hexdigest()}
    write_json(out/"manifest.json",manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k not in ("selected","rejected")},indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--subset-percent",type=int,choices=[50,100],default=50)
    prepare(p.parse_args().subset_percent)
