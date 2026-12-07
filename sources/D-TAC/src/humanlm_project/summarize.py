import argparse
import json
import statistics
from pathlib import Path
from .io import read_json, read_jsonl, write_json, digest
from .protocol import STATES, judge_prompt
from .inference import requests_for

def summarize(root, run_id, panel):
    root = Path(root)
    out = root / "artifacts" / run_id
    samples = read_json(root / "data/validation_panel_500.json")[:panel]
    by_id = {s["sample_id"]: {"sample_id": s["sample_id"], "user_id": s["user_id"], "post_id": s["post_id"],
        "reference": s["completion"], "scores": {}, "generations": {}} for s in samples}
    manifest = read_json(out / "run_manifest.json")
    expected_keys = {r["cache_key"] for r in requests_for(samples, manifest["config"])}
    for gen in read_jsonl(out / "generations.jsonl"):
        if gen["cache_key"] not in expected_keys:
            continue
        if gen["sample_id"] in by_id:
            by_id[gen["sample_id"]]["generations"][gen["task"]] = {
                "parsed": gen.get("parsed"), "raw_generation": gen.get("raw_generation"),
                "latency_seconds": gen.get("latency_seconds"), "output_tokens": gen.get("output_tokens")}
    # Scores are keyed by configuration-bound generation key, never overwrite different configs silently.
    manifest = read_json(out / "run_manifest.json")
    active_generations = expected_keys
    evaluation_manifest_path = out / "evaluation_manifest.json"
    active_judge = read_json(evaluation_manifest_path)["judge"] if evaluation_manifest_path.exists() else manifest["config"]["judge"]
    samples_by_id = {s["sample_id"]: s for s in samples}
    active_score_keys = set()
    for gen in read_jsonl(out / "generations.jsonl"):
        if gen["cache_key"] not in expected_keys or not gen.get("parsed", {}).get("value"):
            continue
        for metric in (["response", "response_states"] if gen["task"] == "response" else [gen["task"]]):
            prompt = judge_prompt(samples_by_id[gen["sample_id"]], metric, gen["parsed"]["value"])
            active_score_keys.add(digest({"generation_key": gen["cache_key"], "metric": metric, "prompt": prompt, "judge": active_judge}))
    for result in read_jsonl(out / "scores.jsonl"):
        if result["sample_id"] not in by_id or result["generation_key"] not in active_generations or result["judge"] != active_judge or result.get("cache_key") not in active_score_keys:
            continue
        prefix = "response_state_" if result["metric"] == "response_states" else "" if result["metric"] == "response" else "direct_"
        for name, score in result["scores"].items():
            by_id[result["sample_id"]]["scores"][prefix + name] = score
    metrics = ["response", *["response_state_"+s for s in STATES], *["direct_"+s for s in STATES]]
    summary = {}
    for metric in metrics:
        values = [x["scores"][metric] for x in by_id.values() if metric in x["scores"]]
        summary[metric] = {"mean": statistics.mean(values) if values else None,
                           "median": statistics.median(values) if values else None,
                           "n_scored": len(values), "n_requested": panel,
                           "missing": panel-len(values), "min": min(values) if values else None, "max": max(values) if values else None}
    gens = [g for g in read_jsonl(out / "generations.jsonl") if g["sample_id"] in by_id and g["cache_key"] in expected_keys]
    runtime = {"generation_records": len(gens), "valid_generations": sum(bool(g.get("parsed", {}).get("value")) for g in gens),
               "input_tokens": sum(g.get("input_tokens", 0) for g in gens), "output_tokens": sum(g.get("output_tokens", 0) for g in gens),
               "generation_latency_seconds": sum(g.get("latency_seconds", 0) for g in gens),
               "max_gpu_allocated_bytes": max((g.get("gpu_peak_allocated_bytes", 0) for g in gens), default=0)}
    result = {"run_id": run_id, "panel": panel, "metrics": summary, "runtime": runtime,
              "interpretation": "Correctness/cost pilot; no hypothesis success claim; missing values excluded with coverage reported."}
    write_json(out / f"summary_{panel}.json", result)
    write_json(out / f"examples_{panel}.json", list(by_id.values()))
    lines = [f"# Released HumanLM pilot: {panel} samples", "", result["interpretation"], "",
             "| Metric | Mean | Coverage |", "|---|---:|---:|"]
    for metric, row in summary.items():
        mean = "NA" if row["mean"] is None else f"{row['mean']:.4f}"
        lines.append(f"| {metric} | {mean} | {row['n_scored']}/{panel} |")
    (out / f"summary_{panel}.md").write_text("\n".join(lines)+"\n")
    return result

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--run-id", default="released-baseline-v1")
    p.add_argument("--panel", type=int, choices=[3,20], default=3)
    a = p.parse_args()
    print(json.dumps(summarize(a.root,a.run_id,a.panel),indent=2))
