"""Offline comparison of a completed closed-Judge checkpoint with0/25 and weekend."""
import argparse, hashlib, json, shutil
from pathlib import Path
STATES=["stance","emotion","belief","value","goal","communication"]
KEYS=["R","S","D"]+[f"{p}/{s}" for s in STATES for p in ["S","D"]]
def old_key(k):
    return {"S":"S_mean","D":"C_mean"}.get(k,k.replace("S/","S_").replace("D/","C_"))
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--step",type=int,default=75,choices=[75,125,175,177,225,276])
    ap.add_argument("--root",type=Path,default=Path("/workspace/humanlm-cache/research/closed-jcn-20261203"))
    ap.add_argument("--historical",type=Path,default=Path("/workspace/research-recovered/reference_original/analysis/output/runpod/rq1_through400/rq1_through400_results.json"))
    ap.add_argument("--historical-step",type=int,default=None)
    a=ap.parse_args();node=f"Jfix{a.step}";historical_step=a.historical_step if a.historical_step is not None else (175 if a.step==177 else a.step)
    for label in ["Jfix0","Jfix25",node]:
        if not (a.root/"evaluations"/label/"summary.json").exists():raise SystemExit(label+" scoring incomplete")
    source=a.root/"analysis/results.json";cur=json.loads(source.read_text());old=json.loads(a.historical.read_text())
    if cur.get("blocked_comparisons"):raise SystemExit(cur["blocked_comparisons"])
    changes=cur.get("RQ1",{}).get(node,{}).get("changes_vs_Q0",{})
    previous=cur.get("RQ1",{}).get(node,{}).get("changes_vs_previous_checkpoint",{})
    if len(changes)!=15:raise SystemExit("Completed checkpoint analysis not ready")
    if previous.get("previous")!="Jfix25" and a.step==75:raise SystemExit("Expected completed25 reference is missing")
    rows=[]
    for k in KEYS:
        ok=old_key(k)
        hist={str(s):next(x for x in old["trajectory"] if x["step"]==s and x["metric"]==ok) for s in [0,25,historical_step]}
        oldchange=next((x for x in old["contrasts"] if x["late"]==historical_step and x["early"]==0 and x["metric"]==ok),None)
        rows.append({"metric":k,"current_means":{str(s):cur["endpoints"][f"Jfix{s}"]["means"][k] for s in [0,25,a.step]},
          "current_change_vs0":changes[k],"current_change_vs_previous":previous.get("metrics",{}).get(k),
          "previous_checkpoint":previous.get("previous"),"weekend_means":hist,"weekend_change_vs0":oldchange,
          "between_run_checkpoint_mean_difference_descriptive_only":cur["endpoints"][node]["means"][k]["mean"]-hist[str(historical_step)]["mean"]})
    limits=["Different training/validation identity mapping and generated outputs prevent treating between-run comparisons as a controlled Judge-only experiment.",
      "Current177 replaces the lost planned175 node by explicit user approval; comparison to historical175 differs by two training updates.",
      "Within-run paired available samples;5000 user-cluster bootstrap draws,seed329; nominal exploratory confidence intervals and one training seed.",
      "Archived direct consistency C is relabeled D, distinct from experiment C.",
      "Current25 used mixed cached A100/L40S outputs; current75 and later are intended A100; actual receipts override assumptions.",
      "DP synchronization runtime handoff at28 applies to current75 and not current25; model/optimizer/RNG/dataloader resumed rather than reset.",
      "Missing scores remain missing; no regeneration, rescoring, model or Judge calls are made by this script."]
    result={"step":a.step,"historical_reference_step":historical_step,"update_counts_differ":a.step!=historical_step,"rows":rows,"limits":limits,"source_sha256":{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,a.historical]},
      "current_generation_diagnostics":{f"Jfix{s}":cur["endpoints"][f"Jfix{s}"]["generation_diagnostics"] for s in [0,25,a.step]},
      "new_model_calls":0,"new_Judge_calls":0,"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    out=a.root/"analysis"/f"j{a.step}_weekend";out.mkdir(exist_ok=True,parents=True)
    (out/"comparison.json").write_text(json.dumps(result,indent=2))
    lines=[f"# Current checkpoint{a.step}: current0/25 and historical checkpoint{historical_step} comparison","",
      "|Metric|Current0|Current25|Current checkpoint|Change vs0 [95% CI],n|Change vs previous [95% CI],n|Historical checkpoint|",
      "|---|---:|---:|---:|---|---|---:|"]
    for r in rows:
        m=r["current_means"];d=r["current_change_vs0"];p=r["current_change_vs_previous"]
        text=f'{p["difference_left_minus_right"]:+.5f} {p["user_cluster_95_ci"]}, {p["paired_n"]}' if p else "unavailable"
        lines.append(f'|{r["metric"]}|{m["0"]["mean"]:.5f}|{m["25"]["mean"]:.5f}|{m[str(a.step)]["mean"]:.5f}|{d["difference_left_minus_right"]:+.5f} {d["user_cluster_95_ci"]}, {d["paired_n"]}|{text}|{r["weekend_means"][str(historical_step)]["mean"]:.5f}|')
    lines+=["",*["- "+s for s in limits]]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")
    shutil.copy2(Path(__file__),out/"reproduce_comparison.py")
    print(json.dumps({"output":str(out),"metrics":len(rows),"new_model_or_Judge_calls":0}))
if __name__=="__main__":main()
