"""Bounded CPU replay on the existing Pod; only aggregate receipts return locally."""
import concurrent.futures as cf
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
import threading
import time


def accounted_cost(usage, generation, cfg):
    """Include upstream BYOK inference even when the router charges zero."""
    p, c = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if not all(isinstance(v, int) and v >= 0 for v in (p, c)):
        raise ValueError("Missing native token usage; retain reservation")
    token_estimate = (p * cfg["input_usd_per_million"] +
                      c * cfg["output_usd_per_million"]) / 1e6
    upstream = generation.get("upstream_inference_cost")
    if upstream is None:
        upstream = (usage.get("cost_details") or {}).get("upstream_inference_cost")
    router = usage.get("cost")
    if not isinstance(router, (int, float)) or not math.isfinite(router) or router < 0:
        raise ValueError("Missing router cost; retain reservation")
    if upstream is not None and (not isinstance(upstream, (int, float)) or
                                 not math.isfinite(upstream) or upstream < 0):
        raise ValueError("Invalid upstream cost")
    provider = max(token_estimate, upstream or 0)
    total = provider + router if generation.get("is_byok") is True else max(provider, router)
    return {"token_estimate_usd": token_estimate, "upstream_reported_usd": upstream,
            "router_usd": router, "conservative_total_usd": total * 1.06}


def verify_byok(data, generation):
    if generation.get("is_byok") is not True:
        raise ValueError("BYOK not confirmed; stop before sustained replay")
    if str(data.get("provider", "")).lower() != "cerebras":
        raise ValueError("Unexpected inference provider")
    if str(generation.get("provider_name", "")).lower() != "cerebras":
        raise ValueError("Unexpected generation provider")
    if data.get("model") != "openai/gpt-oss-120b":
        raise ValueError("Unexpected model")


def inline_identity(data):
    """Use authoritative completion fields without waiting for log indexing."""
    usage = data.get("usage") or {}
    if not isinstance(usage.get("is_byok"), bool):
        return None
    return {"is_byok": usage["is_byok"], "provider_name": data.get("provider"),
            "upstream_inference_cost": (usage.get("cost_details") or {}).get("upstream_inference_cost"),
            "metadata_source": "completion.usage"}


def remote_main(envelope):
    import requests
    root = Path("/workspace/cs329h-research-jcn-20261203")
    sys.path.insert(0, str(root / "src"))
    os.environ["HUMANLM_OFFICIAL_UTILS"] = str(root / "runtime/recipe/humanlm/utils.py")
    from humanlm_project.budget import Ledger
    from humanlm_project.official_judge import group
    from humanlm_project.judge_profile import reasoning_evidence
    from humanlm_project.training_reward import payload
    from humanlm_project.io import write_json
    cfg = envelope["judge"]
    assert cfg["model"] == "openai/gpt-oss-120b" and cfg["reasoning_effort"] == "medium"
    assert cfg["max_tokens"] == 16384 and cfg["group_json_schema"]
    assert envelope["total_cap_usd"] == 2
    out = Path(envelope["output"])
    if not out.is_relative_to("/workspace/humanlm-cache/research/rq3"):
        raise ValueError("Raw evidence must remain on Pod")
    out.mkdir(parents=True, exist_ok=False)
    # Reconfiguration retries share the first attempt's cap; never reset the budget.
    ledger = Ledger(out.parent / "byok-probe-20261203-v1/budget.json",
                    limit=1.85, reserve=0, max_entries=550, strict_limit=True)
    headers = {"Authorization": "Bearer " + envelope["key"]}
    stop = threading.Event()
    deadline = time.monotonic() + 900
    started = time.monotonic()
    rows, selected, seen, reused = [], [], set(), []
    # Reconcile accepted completions from a prior interrupted audit; never pay
    # again for those prompts. Old raw files and original summaries stay intact.
    entries = {x["key"]: x for x in ledger.snapshot()["entries"]}
    for previous in sorted(out.parent.glob("byok-probe-20261203-v*")):
        if previous == out:
            continue
        for f in previous.glob("raw-*.json"):
            raw = json.loads(f.read_text())
            data = raw["response"]
            identity = inline_identity(data)
            if not identity or identity["is_byok"] is not True:
                continue
            verify_byok(data, identity)
            if not reasoning_evidence(data)["verified"] or data["choices"][0]["finish_reason"] != "stop":
                continue
            if len(group(data["choices"][0]["message"]["content"], 4)) != 4:
                continue
            h = hashlib.sha256(raw["prompt"].encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            reused.append({"prompt_sha256": h, "source": str(f)})
            entry_key = previous.name + "-" + h
            if entry_key in entries and entries[entry_key].get("actual_usd") is None:
                ledger.settle(entry_key, accounted_cost(data["usage"], identity, cfg)["conservative_total_usd"])
    remaining = 500 - len(reused)
    if remaining <= 0:
        raise ValueError("500 accepted BYOK groups already exist; no new paid replay")
    pattern = re.compile(r"<\|The Start of Generated ([^\n]+)\|>\n(.*?)\n<\|The End of Generated", re.S)
    for name in ["research-jfix276-cerebras-20261203-r1", "rq2-c-ossm-v1", "rq2-n-ossm-v1"]:
        directory = Path("/workspace/humanlm-cache/research/runs") / name / "judge_raw"
        for f in directory.glob("*.json"):
            try:
                raw = json.loads(f.read_text())
                prompt = raw["prompt"]
                m = pattern.search(prompt)
                if not m:
                    continue
                candidates = json.loads(m[2])
                if not isinstance(candidates, dict) or list(candidates) != ["1", "2", "3", "4"]:
                    continue
                if len(set(candidates.values())) != 4 or any(not t.strip() for t in candidates.values()):
                    continue
                h = hashlib.sha256(prompt.encode()).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                selected.append({"prompt": prompt, "sha256": h, "task": m[1],
                                 "source": str(f)})
                if len(selected) >= remaining:
                    break
            except (ValueError, KeyError, TypeError):
                continue
        if len(selected) >= remaining:
            break
    if len(selected) + len(reused) < 300:
        raise ValueError("Insufficient distinct existing four-candidate requests; no paid call")
    selected.sort(key=lambda x: x["sha256"])
    check = payload(selected[0]["prompt"], cfg)
    if check.get("response_format", {}).get("type") != "json_schema":
        raise ValueError("Runtime lacks current native group schema; no paid call")
    write_json(out / "manifest.json",
               {"judge": cfg, "total_cap_usd": 2, "api_cap_usd": 1.85,
                "incremental_cpu_allowance_usd": .15, "uses_existing_paid_Pod_cpu": True,
                "max_workers": 8, "groups_available": len(selected), "prior_completions_reused": reused,
                "source": [{k: v for k, v in x.items() if k != "prompt"} for x in selected],
                "phases": [{"count": 1, "rpm": None}, {"count": 99, "rpm": 60},
                           {"count": 200, "rpm": 100}, {"count": 200, "rpm": 120}]})
    print(json.dumps({"event": "READY", "groups": len(selected), "prior_reused": len(reused), "max_api_usd": 1.85,
                      "total_cap_usd": 2, "new_gpu_calls": 0}), flush=True)

    def one(index, phase):
        x = selected[index]
        result = {"index": index, "phase": phase, "prompt_sha256": x["sha256"], "task": x["task"]}
        key = out.name + "-" + x["sha256"]
        upper = (((len(x["prompt"].encode()) + 4096) * cfg["input_usd_per_million"] +
                  cfg["max_tokens"] * cfg["output_usd_per_million"]) / 1e6) * 1.06
        try:
            if stop.is_set() or time.monotonic() >= deadline:
                raise RuntimeError("Stopped before request")
            ledger.reserve_cost(key, upper, "BYOK upstream plus gateway")
            body = payload(x["prompt"], cfg)
            sent = time.monotonic()
            result["sent_offset_s"] = sent - started
            res = requests.post("https://openrouter.ai/api/v1/chat/completions",
                                headers=headers, json=body, timeout=(10, 60))
            data = res.json()
            result.update(http_status=res.status_code, inference_latency_s=time.monotonic() - sent)
            write_json(out / f"raw-{index:03d}.json", {"prompt": x["prompt"], "request": body, "response": data})
            usage = data.get("usage") or {}
            if res.status_code != 200 or data.get("error"):
                error = data.get("error") or {}
                meta = error.get("metadata") or {}
                result.update(limit_source=meta.get("limit_source"), retry_after=res.headers.get("Retry-After"),
                              provider_error_code=meta.get("provider_error_code"),
                              error_message=str(error.get("message", ""))[:500])
                if res.status_code in (400, 401, 402, 403, 404, 429) and not data.get("id") and not usage:
                    ledger.settle(key, 0)
                raise RuntimeError("HTTP " + str(res.status_code))
            generation = inline_identity(data)
            if generation is None:
                for delay in (0, .25, .5, 1, 2, 3):
                    if delay:
                        time.sleep(delay)
                    meta = requests.get("https://openrouter.ai/api/v1/generation",
                                        headers=headers, params={"id": data["id"]}, timeout=(10, 15))
                    if meta.status_code == 200 and isinstance(meta.json().get("data"), dict):
                        generation = meta.json()["data"]
                        break
            if generation is None:
                raise ValueError("Cannot audit BYOK generation; keep full reservation")
            write_json(out / f"identity-{index:03d}.json", generation)
            cost = accounted_cost(usage, generation, cfg)
            ledger.settle(key, cost["conservative_total_usd"])
            result.update(cost=cost, usage=usage, provider=data.get("provider"),
                          is_byok=generation.get("is_byok"))
            verify_byok(data, generation)
            evidence = reasoning_evidence(data)
            result["reasoning_evidence"] = evidence
            if not evidence["verified"]:
                raise ValueError("Reasoning evidence missing")
            if data["choices"][0]["finish_reason"] != "stop":
                raise ValueError("Judge output incomplete")
            scores = [v["score"] for v in group(data["choices"][0]["message"]["content"], 4)]
            if len(scores) != 4 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in scores):
                raise ValueError("Native four-score parsing failed")
            result.update(ok=True, scores=scores)
        except Exception as exc:
            stop.set()
            result.update(ok=False, error_type=type(exc).__name__, error=str(exc)[:180])
        result["completed_offset_s"] = time.monotonic() - started
        write_json(out / f"result-{index:03d}.json", result)
        return result

    def report(row):
        rows.append(row)
        if not row["ok"] or len(rows) == 1 or len(rows) % 25 == 0:
            print(json.dumps({"event": "PROGRESS", "done": len(rows),
                              "ok": sum(r["ok"] for r in rows),
                              "last_http": row.get("http_status"),
                              "last_is_byok": row.get("is_byok"),
                              "error": row.get("error"), "limit_source": row.get("limit_source"),
                              "elapsed_s": round(time.monotonic() - started, 2)}), flush=True)

    report(one(0, "smoke"))
    if rows[0]["ok"]:
        with cf.ThreadPoolExecutor(max_workers=8) as pool:
            for begin, end, rpm in [(1, 100, 60), (100, 300, 100), (300, 500, 120)]:
                phase_started = time.monotonic()
                pending = set()
                for index in range(begin, min(end, len(selected))):
                    if stop.is_set() or time.monotonic() >= deadline:
                        break
                    due = phase_started + (index - begin) * 60 / rpm
                    while time.monotonic() < due and not stop.is_set():
                        time.sleep(max(0, min(.25, due - time.monotonic())))
                    while len(pending) >= 8:
                        done, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
                        for f in done:
                            report(f.result())
                    if stop.is_set():
                        break
                    pending.add(pool.submit(one, index, str(rpm)))
                    done = {f for f in pending if f.done()}
                    pending -= done
                    for f in done:
                        report(f.result())
                for f in cf.as_completed(pending):
                    report(f.result())
                if stop.is_set():
                    break
    good = [x for x in rows if x["ok"]]
    lats = sorted(x["inference_latency_s"] for x in good)
    stages = {}
    for phase in ["smoke", "60", "100", "120"]:
        items = [x for x in rows if x["phase"] == phase and "sent_offset_s" in x]
        if items:
            elapsed = max(x["completed_offset_s"] for x in items) - min(x["sent_offset_s"] for x in items)
            stages[phase] = {"requests": len(items), "successful": sum(x["ok"] for x in items),
                             "wall_s": elapsed, "realized_completed_RPM": len(items) * 60 / elapsed,
                             "token_counts": {k: sum((x.get("usage") or {}).get(k, 0) for x in items)
                                              for k in ["prompt_tokens", "completion_tokens"]},
                             "cached_prompt_tokens": sum(((x.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0) for x in items)}
    snapshot = ledger.snapshot()
    committed = sum(x["actual_usd"] if x.get("actual_usd") is not None else x["reserved_usd"]
                    for x in snapshot["entries"])
    reported_router, reported_byok = 0., 0.
    for directory in out.parent.glob("byok-probe-20261203-v*"):
        for f in directory.glob("raw-*.json"):
            usage = json.loads(f.read_text())["response"].get("usage") or {}
            reported_router += usage.get("cost") or 0
            if usage.get("is_byok") is True:
                reported_byok += (usage.get("cost_details") or {}).get("upstream_inference_cost") or 0
    summary = {"output": str(out), "attempted": len(rows), "successful": len(good),
               "prior_BYOK_completions_reused": len(reused),
               "total_accepted_BYOK_groups": len(good) + len(reused),
               "byok_confirmed": sum(x.get("is_byok") is True for x in rows),
               "parse_failures_or_other_errors": [x for x in rows if not x["ok"]],
               "latency_p50_s": statistics.median(lats) if lats else None,
               "latency_p95_s": lats[int(.95 * (len(lats) - 1))] if lats else None,
               "conservative_api_committed_usd": committed, "total_cap_usd": 2,
               "reported_router_charge_usd_all_attempts": reported_router,
               "reported_BYOK_provider_charge_usd_all_attempts": reported_byok,
               "incremental_cpu_allowance_usd": .15, "new_gpu_calls": 0,
               "wall_s": time.monotonic() - started, "stages": stages,
               "sustained_test_completed": len(good) == len(selected) and not stop.is_set(),
               "note": "Own BYOK route only; not proof old shared pool is fixed or a long-term SLA"}
    write_json(out / "summary.json", summary)
    print("SUMMARY " + json.dumps(summary), flush=True)
    return summary


def launch(attempt="v1"):
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "src"))
    from humanlm_project.credentials import project_environment
    env = project_environment(root)
    key = env["RUNPOD_SSH_KEY_PATH"]
    if len(key) > 2 and key[1] == ":":
        key = "/mnt/" + key[0].lower() + key[2:].replace("\\", "/")
    profile = json.loads((root.parent / "cs329h-research/research/launches/JCN-20261203/judges.json").read_text())["training"]
    if not re.fullmatch(r"v[1-9][0-9]*", attempt):
        raise ValueError("Explicit versioned attempt name required")
    envelope = {"key": env["OPENROUTER_API_KEY_BYOK"], "judge": profile, "total_cap_usd": 2,
                "output": "/workspace/humanlm-cache/research/rq3/byok-probe-20261203-" + attempt,
                "code": Path(__file__).read_text()}
    bootstrap = ("import json,sys; p=json.load(sys.stdin); n={'__name__':'remote_probe'};"
                 "exec(compile(p.pop('code'),'byok_cpu_probe.py','exec'),n);n['remote_main'](p)")
    cmd = ["ssh", "-i", key, "-p", env["RUNPOD_SSH_PORT"], "-o", "BatchMode=yes",
           "-o", "ConnectTimeout=15", "-o", "StrictHostKeyChecking=yes",
           env["RUNPOD_SSH_USER"] + "@" + env["RUNPOD_SSH_HOST"],
           "/workspace/humanlm-env/bin/python -c " + shlex.quote(bootstrap)]
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
    process.stdin.write(json.dumps(envelope))
    process.stdin.close()
    for line in process.stdout:
        print(line, end="", flush=True)
        if line.startswith("SUMMARY "):
            # Aggregate metrics only; no raw prompts, completions or credentials.
            summary = json.loads(line[len("SUMMARY "):])
            target = root / "artifacts/byok-cpu-probe-20261203-summary.json"
            target.parent.mkdir(exist_ok=True)
            target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return process.wait()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run-ssh"])
    parser.add_argument("--attempt", default="v1")
    args = parser.parse_args()
    raise SystemExit(launch(args.attempt))
