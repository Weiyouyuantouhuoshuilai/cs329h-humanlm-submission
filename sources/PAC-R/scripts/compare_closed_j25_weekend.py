"""Compare completed closed-Judge J25 with archived weekend results; no API calls."""
import argparse, hashlib, json
from pathlib import Path

STATES = ["stance", "emotion", "belief", "value", "goal", "communication"]
KEYS = ["R", "S", "D"] + [f"{p}/{s}" for s in STATES for p in ["S", "D"]]

def old_key(key):
    if key == "S": return "S_mean"
    if key == "D": return "C_mean"
    return key.replace("S/", "S_").replace("D/", "C_")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--current", type=Path, default=Path("/workspace/humanlm-cache/research/closed-jcn-20261203/analysis/results.json"))
    ap.add_argument("--historical", type=Path, default=Path("/workspace/research-recovered/reference_original/analysis/output/runpod/rq1_through400/rq1_through400_results.json"))
    ap.add_argument("--output", type=Path, default=Path("/workspace/humanlm-cache/research/closed-jcn-20261203/analysis/j25_weekend"))
    args = ap.parse_args()
    panel = args.current.parent.parent / "evaluations/Jfix25"
    if not (panel / "summary.json").exists():
        raise SystemExit("J25 scoring is incomplete; no comparison report written.")
    new = json.loads(args.current.read_text())
    if "Jfix25" not in new.get("RQ1", {}):
        raise SystemExit("Completed J25 analysis is not available yet.")
    if new.get("blocked_comparisons"):
        raise SystemExit(new["blocked_comparisons"])
    old = json.loads(args.historical.read_text())
    new_changes = new["RQ1"]["Jfix25"]["changes_vs_Q0"]
    rows = []
    for key in KEYS:
        ok = old_key(key)
        legacy = {str(step): next(x for x in old["trajectory"] if x["step"] == step and x["metric"] == ok) for step in [0,25]}
        prev_change = next(x for x in old["contrasts"] if x["late"] == 25 and x["early"] == 0 and x["metric"] == ok)
        rows.append({
            "metric": key,
            "weekend": {"step0": legacy["0"], "step25": legacy["25"], "paired_change": prev_change},
            "current": {"step0": new["endpoints"]["Jfix0"]["means"][key], "step25": new["endpoints"]["Jfix25"]["means"][key], "paired_change": new_changes[key]},
            "difference_of_paired_changes_descriptive_only": new_changes[key]["difference_left_minus_right"] - prev_change["mean_difference"],
        })
    limits = [
        "Same nominal frozen500 sample panel, but archived vs repaired identity mapping changes some generation inputs; no claim of identical prompts for all500.",
        "Both stages use GPT-5-mini training Judge and Haiku4.5 evaluation model family; actual request/provenance evidence remains in each stage. Model-family agreement is not proof of identical service snapshots for every historical call.",
        "Current J25 generation used cached A100 outputs and an L40S continuation; current full checkpoint also later passed through a documented DP synchronization runtime handoff at28.",
        "Current endpoint25 predates the DP synchronization runtime handoff; do not attribute its differences to post28 code.",
        "Within-run changes use paired available samples and nominal user-cluster confidence intervals; different missingness means paired n can vary.",
        "Between-run level differences and differences of changes are descriptive, without an asserted paired cross-run causal estimate.",
        "Single training seed; neither positive early scores nor overlapping intervals certify final reproduction.",
        "Old reports called direct-state consistency C; it is relabeled D here to avoid confusing it with experiment C.",
    ]
    result = {"rows": rows, "current_generation_diagnostics": {k: new["endpoints"][k]["generation_diagnostics"] for k in ["Jfix0","Jfix25"]},
              "old_state_generation_style": [x for x in old.get("style", []) if x["step"] in [0,25]],
              "limits": limits, "new_model_or_Judge_calls": 0,
              "sources": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.current,args.historical]},
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"comparison.json").write_text(json.dumps(result,indent=2))
    lines = ["# Closed-Judge J25 versus weekend trajectory", "",
             "Old direct consistency C is named D here. Deltas below are within-run paired changes.", "",
             "|Metric|Weekend0|Weekend25|Weekend delta [95% CI], n|Current0|Current25|Current delta [95% CI], n|",
             "|---|---:|---:|---|---:|---:|---|"]
    for r in rows:
        o,n=r["weekend"],r["current"];oc=o["paired_change"];nc=n["paired_change"]
        lines.append(f'|{r["metric"]}|{o["step0"]["mean"]:.5f}|{o["step25"]["mean"]:.5f}|{oc["mean_difference"]:+.5f} {oc["user_ci95"]}, {oc["n"]}|{n["step0"]["mean"]:.5f}|{n["step25"]["mean"]:.5f}|{nc["difference_left_minus_right"]:+.5f} {nc["user_cluster_95_ci"]}, {nc["paired_n"]}|')
    lines += ["", *["- "+x for x in limits]]
    (args.output/"REPORT.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({"output":str(args.output),"metrics":len(rows),"new_model_or_Judge_calls":0}))

if __name__ == "__main__":
    main()
