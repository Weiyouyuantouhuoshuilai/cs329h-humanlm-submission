"""Summarize J-TAC fixed-panel scores and output behavior from the Pod artifacts."""
from pathlib import Path
from statistics import mean
import argparse
import csv

from humanlm_project.io import digest, read_json, read_jsonl, write_json
from humanlm_project.research_endpoint_analysis import output_diagnostics, score_vectors

STEPS = (0, 25, 75, 125, 175, 200)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    a = p.parse_args().stage
    run = a / "runs/rq4-jtac-q-native-v1"
    out = a / "analysis"
    out.mkdir(exist_ok=True)
    j0 = Path("/workspace/restored-j-orig/evaluations/Jorig0")
    samples = read_json(j0 / "samples.json")
    results = {}
    for step in STEPS:
        folder = run / "evaluations" / f"JTAC{step}" if step else j0
        if not (folder / "summary.json").exists():
            continue
        assert read_json(folder / "samples.json") == samples
        scores = read_jsonl(folder / "scores.jsonl")
        by_sample = score_vectors(scores, samples)
        metrics = {}
        for name, key in (("R", "R"), ("S", "S_mean"), ("D", "D_mean")):
            valid = [x[key] for x in by_sample.values() if key in x]
            metrics[name] = {"mean": mean(valid), "n": len(valid)}
        generations = read_jsonl(folder / "generations.jsonl")
        results[step] = {"metrics": metrics, "generation_diagnostics": output_diagnostics(generations, len(samples)),
                         "summary": read_json(folder / "summary.json"), "directory": str(folder)}
    write_json(out / "jtac_output_diagnostics.json",
               {"panel_n": len(samples), "panel_sha256": digest(samples), "nodes": results})
    with (out / "jtac_endpoint_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Step", "R", "R_n", "S", "S_n", "D", "D_n", "communication_words",
                         "communication_over15_fraction", "communication_length_finish"])
        for step, data in results.items():
            d = data["generation_diagnostics"]["communication"]
            a = data["metrics"]
            writer.writerow([step, *(a[k][t] for k in ("R", "S", "D") for t in ("mean", "n")),
                             d["mean_words"], d["over15_fraction"], d["length_finish"]])
    lines = ["# J-TAC on the fixed Humanual-Opinion panel", "",
             "J-TAC starts from J0 and shares one model across response and six direct-state tasks. Each optimizer",
             "step trains on one of the seven tasks. Steps 1–35 use balanced warm-up and adaptive allocation begins",
             "at step 36. J-orig uses mixed-task batches. The isolated J-TAC runtime uses FSDP microbatch-count",
             "synchronization across eight ranks. The training recipe and fixed-panel protocol are otherwise aligned.", "",
             "| Step | R | S | D | Communication words |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for step, v in results.items():
        values = " | ".join(f"{v['metrics'][k]['mean']:.5f} ({v['metrics'][k]['n']})" for k in ("R", "S", "D"))
        words = v["generation_diagnostics"]["communication"]["mean_words"]
        lines.append(f"| {step} | {values} | {words:.1f} |")
    final = out / "JTAC200_paired.json"
    if final.exists():
        comp = read_json(final)
        lines += ["", "## Step 200 paired differences", "",
                  "J-TAC minus comparator. Brackets give nominal 95% user-cluster intervals.", "",
                  "| Comparator | R | S | D |", "| --- | --- | --- | --- |"]
        for name, vals in comp["paired"].items():
            stats = []
            for metric in ("R", "S", "D"):
                x = vals[metric]
                lo, hi = x["user_cluster_95_ci"]
                stats.append(f"{x['difference_left_minus_right']:+.5f} [{lo:+.5f}, {hi:+.5f}]")
            lines.append(f"| {name} | " + " | ".join(stats) + " |")
    else:
        lines += ["", "The table contains all scored checkpoints available at the time of this analysis."]
    lines += ["", "Six-dimensional means use complete cases. The confidence intervals quantify panel uncertainty",
              "under user-cluster resampling. Each condition uses one training seed. Interpret J-TAC versus J-orig",
              "as a comparison of the combined batching and allocation intervention.", ""]
    (out / "REPORT.md").write_text("\n".join(lines))
    print("confirmed fixed-panel nodes", list(results))

if __name__ == "__main__":
    main()
