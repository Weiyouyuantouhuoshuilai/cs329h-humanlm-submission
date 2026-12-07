import argparse
import json
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from .io import digest, read_json, write_json
from .credentials import load_project_env

def prepare(root, seed=329):
    root = Path(root)
    lock = read_json(root / "configs/upstream.lock.json")["dataset"]
    file = hf_hub_download(lock["repository"], "data/val-00000-of-00001.parquet",
                           repo_type="dataset", revision=lock["revision"], token=load_project_env(root).get("HF_TOKEN", False))
    table = pq.read_table(file)
    rows = table.to_pylist()
    identities = []
    for idx, row in enumerate(rows):
        content_hash = digest(row)
        identity = digest({"revision": lock["revision"], "split": "val", "row_index": idx, "row_hash": content_hash})
        identities.append({"sample_id": identity, "row_index": idx, "row_hash": content_hash,
                           "user_id": row["user_id"], "post_id": row["post_id"], "turn_id": row["turn_id"]})
    order = sorted(identities, key=lambda x: digest({"seed": seed, "sample_id": x["sample_id"]}))
    out = root / "data"
    pq.write_table(table, out / "validation.parquet")
    manifest = {"dataset": lock, "split": "val", "seed": seed, "sampling": "sha256(seed,sample_id) ascending; no score filtering",
                "source_file": file, "schema": str(table.schema), "total_validation_rows": len(rows),
                "panels": {str(n): [x["sample_id"] for x in order[:n]] for n in (3, 5, 20, 100, 500)}, "samples": order}
    write_json(out / "validation_manifest.json", manifest)
    write_json(root / "configs/validation_manifest.json", {k: v for k, v in manifest.items() if k not in ("source_file", "schema")})
    selected = []
    for entry in order[:500]:
        row = rows[entry["row_index"]]
        selected.append({"sample_id": entry["sample_id"], "source_row": entry["row_index"], "row_hash": entry["row_hash"], **row})
    write_json(out / "validation_panel_500.json", selected)
    info = {"rows": len(rows), "unique_users": len(set(r["user_id"] for r in rows)), "unique_posts": len(set(r["post_id"] for r in rows)),
            "columns": table.column_names, "manifest_sha256": digest(manifest), "split": "val", "test_accessed": False}
    write_json(out / "dataset_inspection.json", info)
    return info

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    args = p.parse_args()
    print(json.dumps(prepare(args.root), indent=2))
