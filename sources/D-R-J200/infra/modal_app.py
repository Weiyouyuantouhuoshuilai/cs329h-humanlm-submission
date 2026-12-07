"""Bounded, non-deployed Modal batch execution. No public endpoints or hub uploads."""
import os
import time
import uuid
from pathlib import Path
import modal
from humanlm_project.io import digest, read_json, write_json, read_jsonl
from humanlm_project.budget import Ledger
from humanlm_project.official_guard import require_official_attestation
from humanlm_project.inference import requests_for

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("cs329h-humanlm")
volume = modal.Volume.from_name("cs329h-humanlm-cache", create_if_missing=True, version=2)
image = (modal.Image.from_registry("pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime")
         .pip_install("transformers==4.57.1", "huggingface-hub==0.36.2", "jinja2==3.1.6")
         .env({"HF_HOME": "/cache/huggingface", "PYTHONPATH": "/root/src", "HF_HUB_DISABLE_TELEMETRY": "1",
               "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(ROOT / "src", remote_path="/root/src"))

@app.function(image=image, gpu="L40S", cpu=2, memory=32768, timeout=2400,
              max_containers=1, retries=0, volumes={"/cache": volume})
def generate_remote(requests, config, run_id):
    import sys
    sys.path.insert(0, "/root/src")
    from humanlm_project.inference import generate
    import json
    result = generate(requests, config, f"/cache/runs/{run_id}/generations.jsonl", volume.commit)
    return json.loads(json.dumps(result))

@app.local_entrypoint()
def main(panel: int = 3, offset: int = 0, run_id: str = "released-baseline-v1"):
    if panel not in (3, 20) or offset < 0 or offset >= panel:
        raise ValueError("Only authorized nested 3/20 panels are runnable")
    config = read_json(ROOT / "configs/baseline.json")
    require_official_attestation(ROOT)
    samples = read_json(ROOT / "data/validation_panel_500.json")[offset:panel]
    requests = requests_for(samples, config)
    out = ROOT / "artifacts" / run_id
    prior = {r["cache_key"]: r for r in read_jsonl(out / "generations.jsonl")}
    requests = [r for r in requests if r["cache_key"] not in prior or not prior[r["cache_key"]].get("parsed", {}).get("value")]
    if not requests:
        print("All requested generations already cached.")
        return
    ledger = Ledger(ROOT / "artifacts/budget.json")
    entries = ledger.snapshot()["entries"]
    if sum(e["kind"] == "gpu" for e in entries) >= config["budget"]["max_gpu_attempts"]:
        raise RuntimeError("GPU attempt cap reached; reconcile before retry")
    if not any(e["key"] == "storage-and-build-reserve" for e in entries):
        ledger.reserve_cost("storage-and-build-reserve", 2.0, "storage-build-network")
    # Include 10-minute startup margin in the reservation; retain full reservation until billing reconciliation.
    rate = 0.000542 + 2 * 0.0000131 + 32 * 0.00000222
    upper = rate * 3000
    attempt_id = "gpu-" + uuid.uuid4().hex
    ledger.reserve_cost(attempt_id, upper, "gpu")
    write_json(out / "run_manifest.json", {"run_id": run_id, "config": config,
        "upstream": read_json(ROOT / "configs/upstream.lock.json"), "panel": panel,
        "sample_ids": [s["sample_id"] for s in read_json(ROOT / "data/validation_panel_500.json")[:panel]],
        "request_keys": [r["cache_key"] for r in requests], "config_hash": digest(config),
        "attempt_id": attempt_id, "budget_reservation_usd": upper,
        "local_source_hashes": {str(f.relative_to(ROOT)): digest(f.read_text()) for base in ("src", "infra") for f in (ROOT/base).rglob("*.py")}})
    write_json(out / "manifests" / f"{attempt_id}.json", read_json(out / "run_manifest.json"))
    print(f"Launching {len(requests)} requests; max reservation USD {upper:.3f}; no automatic GPU retries.", flush=True)
    t0 = time.monotonic()
    result = generate_remote.remote(requests, config, run_id)
    merged = {r["cache_key"]: r for r in read_jsonl(out / "generations.jsonl")}
    merged.update({r["cache_key"]: r for r in result["records"]})
    from humanlm_project.io import canonical
    (out / "generations.jsonl").write_text("".join(canonical(r) + "\n" for r in merged.values()))
    write_json(out / f"{attempt_id}.json", {"wall_seconds": time.monotonic()-t0,
        "gpu_function_seconds": result["elapsed_seconds"], "estimated_compute_usd": result["elapsed_seconds"]*rate,
        "reserved_usd": upper, "billing_reconciled": False})
    print(f"Downloaded {len(result['records'])} records to {out}")
