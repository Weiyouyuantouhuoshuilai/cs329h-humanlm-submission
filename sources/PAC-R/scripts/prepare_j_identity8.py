#!/usr/bin/env python3
"""Prepare the single-J replay bundle locally. Never starts paid work."""
import argparse,copy,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from humanlm_project.research import preset,validate
from humanlm_project.research_runtime import compile_launch
from humanlm_project.io import digest
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--output",required=True,type=Path)
p.add_argument("--run-id",default="j-identity8-weekend-v1")
p.add_argument("--original",action="store_true",help="Native identity mapping; all other science remains the same.")
p.add_argument("--assets",type=Path,help="Explicit remote asset paths; no files are downloaded.")
p.add_argument("--project-root",default="/workspace/cs329h-weekend")
p.add_argument("--storage-root",default="/workspace/humanlm-cache/research/weekend")
p.add_argument("--stop-step",type=int,default=200)
a=p.parse_args()
if a.output.exists():p.error("Use a new output directory; frozen plans are never overwritten.")
c=preset("J-fix",a.run_id)
c["science"]["identity_fix"]=not a.original
c["resources"].update(gpu_ids=list(range(8)),storage_root=a.storage_root)
c["execution"]["stop_step"]=a.stop_step
validate(c)
inputs={"train_samples":"/workspace/BIND_TRAIN_SAMPLES/samples.json",
        "train_source_manifest":"/workspace/BIND_TRAIN_SAMPLES/source_manifest.json",
        "validation_samples":"/workspace/BIND_HISTORICAL_500/samples.json",
        "identity_manifest":"/workspace/research-recovered/data/identity/manifest.json",
        "weekend_training_manifest":"/workspace/research-recovered/reference_original/data/training/opinion-50p/manifest.json",
        "model_path":"/workspace/humanlm-cache/models/Qwen3-8B",
        "model_receipt":"/workspace/humanlm-cache/models/Qwen3-8B.export_receipt.json"}
if a.assets:inputs.update(json.loads(a.assets.read_text()))
data=a.storage_root+"/data/"+a.run_id;run=a.storage_root+"/runs/"+a.run_id
frozen=a.storage_root+"/frozen/"+a.run_id
b=json.loads((ROOT/"research/bindings/slot-a.example.json").read_text())
b.update(project_root=a.project_root,runtime_root=a.project_root+"/runtime",
         model_path=inputs["model_path"],train_file=data+"/train.parquet",
         val_file=data+"/validation500.parquet",validation_size=500,
         ray_cpus=32,checkpoint_frequency=25,checkpoint_keep=2)
spec=compile_launch(c,b)
base={"project_root":a.project_root,"identity_manifest":inputs["identity_manifest"],
      "identity_fix":not a.original,"recipe":b["runtime_root"]+"/recipe/humanlm"}
prepare={**base,"samples_file":inputs["train_samples"],
         "source_manifest_file":inputs["train_source_manifest"],
         "weekend_training_manifest":inputs["weekend_training_manifest"],
         "validation_samples_file":inputs["validation_samples"],"validation_size":500,
         "active_tasks":c["science"]["active_tasks"],"conditioning":False,"output":data}
freeze={**base,"config":c,"bindings":b,"training_manifest":data+"/manifest.json",
        "checkpoints":[25,75,125,175,200,276],"output":frozen}
preflight={**base,"config_file":frozen+"/config-stop-"+str(a.stop_step)+".json",
           "bindings_file":frozen+"/bindings.json","model_receipt":inputs["model_receipt"],
           "training_manifest":data+"/manifest.json","checks_during_training":True,
           "output":run+"/preflight.json"}
train={**base,"config_file":preflight["config_file"],"bindings_file":preflight["bindings_file"],
       "asset_receipt":preflight["output"]}
a.output.mkdir(parents=True)
for name,value in {"config.json":c,"bindings.json":b,"assets.json":inputs,
                   "prepare-training.json":prepare,"freeze-training.json":freeze,
                   "preflight.json":preflight,"train.json":train,"launch.preview.json":spec}.items():
 (a.output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
ref=ROOT.parent/"cs329h-runpod/artifacts/runpod-bootstrap/resolved_config.json"
summary={"run_id":a.run_id,"runtime_profile":c["science"]["runtime_profile"],
         "identity_fix":not a.original,"gpus":8,"horizon":276,"execute_stop":a.stop_step,
         "native_dataset":True,"engine_cap_added":False,"extra_training_or_probe":False,
         "evaluation_nodes":[25,75,125,175,200],"panel_size":500,
         "output":str(a.output.resolve()),"asset_paths_are_examples":not bool(a.assets),
         "historical_reference":str(ref),"paid_actions_started":False,
         "authorization_required_before_preflight_or_training":True}
(a.output/"plan.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,ensure_ascii=False,indent=2))
