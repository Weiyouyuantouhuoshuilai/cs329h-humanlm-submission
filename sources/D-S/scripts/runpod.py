#!/usr/bin/env python3
"""Local preparation by default; explicit actions on the user-created Pod only."""
import argparse, json, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
from humanlm_project.runpod_runtime import settings, source_identity, preflight, install_paths, train, export
from humanlm_project.io import read_json
p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="action",required=True)
sub.add_parser("plan")
f=sub.add_parser("preflight");f.add_argument("--cpu-only",action="store_true")
sub.add_parser("install-paths")
t=sub.add_parser("train");t.add_argument("--stop-step",type=int,default=276);t.add_argument("--resume-step",type=int)
sub.add_parser("status");sub.add_parser("request-stop")
e=sub.add_parser("export");e.add_argument("--step",type=int,required=True)
s=sub.add_parser("seal");s.add_argument("--step",type=int,required=True);s.add_argument("--destination",required=True)
v=sub.add_parser("verify-backup");v.add_argument("snapshot")
x=sub.add_parser("restore");x.add_argument("snapshot")
g=sub.add_parser("generate");g.add_argument("--target",required=True)
a=p.parse_args();cfg,profile,execution=settings();out=Path("/workspace/humanlm-cache/runs")/cfg["run_id"]
if a.action=="plan": result={"run_id":cfg["run_id"],"base_image":profile["base_image"],"gpu_count":8,"horizon":276,"global_batch":32,"group_size":4,"primary_selected":profile["primary_selected"],"authorization_approved":read_json(ROOT/cfg["authorization_file"])["approved"],"paid_actions_started":False}
elif a.action=="install-paths":install_paths();result={"paths":"prepared"}
elif a.action=="preflight":result=preflight(a.cpu_only)
elif a.action=="train":result=train(a.stop_step,a.resume_step)
elif a.action=="status":
    marker=out/"latest_checkpointed_iteration.txt";metrics=out/"train_metrics.jsonl"
    result={"run_id":cfg["run_id"],"latest_checkpoint":marker.read_text().strip() if marker.exists() else None,"last_metric":json.loads(metrics.read_text().splitlines()[-1]) if metrics.exists() and metrics.stat().st_size else None,"pid":read_json(out/"trainer_pid.json") if (out/"trainer_pid.json").exists() else None}
elif a.action=="request-stop":
    if not out.exists():raise RuntimeError("Run does not exist")
    (out/"STOP_AFTER_STEP").touch();result={"stop_requested":True,"behavior":"Finish current step, then full checkpoint and exit; not immediate interruption"}
elif a.action=="export":result=export(a.step)
elif a.action in ("seal","verify-backup","restore"):
    from humanlm_project.runpod_recovery import seal,verify,restore
    if a.action=="seal":result=seal(out,a.destination,a.step,cfg,source_identity()["sha256"])
    elif a.action=="verify-backup":result=verify(a.snapshot,cfg,source_identity()["sha256"])
    else:result=restore(a.snapshot,out,cfg,source_identity()["sha256"])
else:
    from humanlm_project.training_runtime import require_authorization
    require_authorization(cfg,ROOT/cfg["authorization_file"])
    if a.target not in ["base_step0","released_anchor","paper_test",*[f"checkpoint_{n}" for n in cfg["comparison_steps"]]]:raise ValueError("Unknown evaluation target")
    from humanlm_project.runpod_runtime import LocalVolume,clock_remaining
    clock_remaining(cfg)
    os.environ.update(HUMANLM_COMPUTE_BACKEND="runpod",CUDA_VISIBLE_DEVICES="0",HUMANLM_CACHE_ROOT="/workspace/humanlm-cache")
    os.environ.pop("HUMANLM_MODAL_VOLUME",None);sys.path.insert(0,str(ROOT/"evaluation"))
    from joint_runtime import generate
    result=generate(cfg,out/"evaluations"/a.target/"manifest.json",LocalVolume(),7200 if a.target=="paper_test" else 1800)
print(json.dumps(result,ensure_ascii=False,indent=2))
