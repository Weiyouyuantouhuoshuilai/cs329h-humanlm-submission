import argparse
import json
import os
import time
import uuid
from pathlib import Path
from .credentials import load_project_env
from .official_guard import require_official_attestation
from .budget import Ledger
from .io import digest, read_json, read_jsonl, append_jsonl, write_json
from .protocol import STATES, judge_prompt
from .scores import parse_scores
from .inference import requests_for
from .llm_gateway import OpenRouterGateway, reported_cost, verify_provider, GatewayAccessError, ProviderMismatchError

def chargeable_attempt_count(attempts, failures, key):
    # Explicit provider rejections are terminal, not model executions; preserve their full cost reserves.
    rejected = {f["attempt_id"] for f in failures if f.get("error_type") in (
        "BadRequestError", "AuthenticationError", "PermissionDeniedError", "NotFoundError", "GatewayAccessError")}
    return sum(a["cache_key"] == key and a["attempt_id"] not in rejected for a in attempts)

def bounded_attempt_limit(configured, override=None):
    value = configured if override is None else override
    if not 1 <= value <= 5:
        raise ValueError("Attempt cap must be within upstream default maximum5")
    return value

def evaluate(root, run_id="released-baseline-v1", panel=3, shard_index=0, shard_count=1, max_attempts=None):
    if shard_count not in (1,2,4) or not 0 <= shard_index < shard_count:
        raise ValueError("Invalid bounded scoring shard")
    root = Path(root)
    load_project_env(root, required=("OPENROUTER_API_KEY",))
    config = read_json(root / "configs/baseline.json")
    judge = config["judge"]
    attempt_cap = bounded_attempt_limit(judge["max_attempts"], max_attempts)
    official_audit = require_official_attestation(root)
    # Disable SDK automatic retries: every paid attempt must be reserved and persisted.
    client = OpenRouterGateway()
    ledger = Ledger(root / "artifacts/budget.json")
    out = root / "artifacts" / run_id
    rows = read_json(root / "data/validation_panel_500.json")[:panel]
    samples = {s["sample_id"]: s for s in rows}
    expected_keys = {r["cache_key"] for r in requests_for(rows, config)}
    gens = [g for g in read_jsonl(out / "generations.jsonl") if g["cache_key"] in expected_keys]
    gens = [g for i,g in enumerate(gens) if i % shard_count == shard_index]
    existing = {r["cache_key"]: r for r in read_jsonl(out / "scores.jsonl")}
    attempts = read_jsonl(out / "judge_attempts.jsonl")
    failures = read_jsonl(out / "judge_failures.jsonl")
    evaluation_manifest = {"judge": judge, "config": config, "panel": panel, "expected_generation_keys": sorted(expected_keys), "shard_count": shard_count, "runtime_attempt_cap": attempt_cap, "official_audit_fingerprint": official_audit["fingerprint"]}
    if shard_index == 0:
        write_json(out / "evaluation_manifest.json", evaluation_manifest)
        write_json(out / "evaluation_manifests" / f"{digest(evaluation_manifest)}.json", evaluation_manifest)
    for gen in gens:
        if gen["sample_id"] not in samples or not gen.get("parsed", {}).get("value"):
            continue
        sample = samples[gen["sample_id"]]
        metrics = ["response", "response_states"] if gen["task"] == "response" else [gen["task"]]
        for metric in metrics:
            prompt = judge_prompt(sample, metric, gen["parsed"]["value"])
            key = digest({"generation_key": gen["cache_key"], "metric": metric, "prompt": prompt, "judge": judge})
            if key in existing:
                continue
            previous = chargeable_attempt_count(attempts, failures, key)
            for attempt in range(previous, attempt_cap):
                # UTF-8 bytes + overhead is a conservative token ceiling; no hidden tools/caching.
                input_bound = len(prompt.encode()) + 1024
                upper = (input_bound*judge["input_usd_per_million"] + judge["max_tokens"]*judge["output_usd_per_million"])/1e6
                attempt_id = "judge-" + uuid.uuid4().hex
                ledger.reserve_cost(attempt_id, upper, "judge")
                record = {"cache_key": key, "sample_id": gen["sample_id"], "generation_key": gen["cache_key"],
                          "metric": metric, "judge": judge, "prompt": prompt, "attempt": attempt+1,
                          "attempt_id": attempt_id, "reserved_usd": upper, "runtime_attempt_cap": attempt_cap}
                # Persist before network I/O so process death cannot cause unbounded retries.
                append_jsonl(out / "judge_attempts.jsonl", {**record, "status": "started"})
                started = time.monotonic()
                try:
                    response = client.complete(prompt, judge)
                    raw = response["text"]
                    usage = response["usage"]
                    actual = reported_cost(response, judge)
                    ledger.settle(attempt_id, actual)
                    record.update(raw_output=raw, usage=usage, latency_seconds=time.monotonic()-started,
                                  actual_usd=actual, provider_model=response["model"], provider_name=response["provider"],
                                  gateway_generation_id=response["generation_id"], stop_reason=response["stop_reason"],
                                  gateway_raw_response=response["raw_response"])
                    # Always save raw output, including malformed or truncated judge replies.
                    write_json(out / "judge_raw" / f"{attempt_id}.json", record)
                    verify_provider(response, judge)
                    if response["stop_reason"] in ("max_tokens", "length"):
                        raise ValueError("Judge output truncated")
                    scores = parse_scores(raw, metric, STATES)
                    final = {**record, "scores": scores, "status": "ok"}
                    append_jsonl(out / "scores.jsonl", final)
                    existing[key] = final
                    print(f"judge {gen['sample_id'][:10]} {metric}: {scores}", flush=True)
                    break
                except Exception as error:
                    # Preserve the provider message after removing configured credential values.
                    from dotenv import dotenv_values
                    message = str(getattr(error, "message", type(error).__name__))
                    for secret in dotenv_values(root / ".env", interpolate=False).values():
                        if secret and len(secret) > 6:
                            message = message.replace(secret, "[REDACTED]")
                    record["provider_error_message"] = message
                    append_jsonl(out / "judge_failures.jsonl", {**record, "status": "failed",
                        "error_type": type(error).__name__, "latency_seconds": time.monotonic()-started})
                    print(f"judge failure {metric}: {type(error).__name__}", flush=True)
                    if type(error).__name__ in ("AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError", "GatewayAccessError", "ProviderMismatchError"):
                        raise RuntimeError(f"Judge access blocker: {type(error).__name__}: {message}") from None
                    if attempt+1 < attempt_cap:
                        time.sleep(2)
    return len(existing)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--run-id", default="released-baseline-v1")
    p.add_argument("--panel", type=int, choices=[3, 20], default=3)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, choices=[1,2,4], default=1)
    p.add_argument("--max-attempts", type=int, choices=[1,2,3,4,5], default=None)
    args = p.parse_args()
    print("Total cached successful judge results:", evaluate(args.root, args.run_id, args.panel, args.shard_index, args.shard_count, args.max_attempts))
