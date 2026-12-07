"""Compose the actual patched upstream launcher with Hydra, without importing torch or training."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from hydra import compose,initialize_config_dir
from omegaconf import OmegaConf
from humanlm_project.io import read_json,write_json,digest
from humanlm_project.training_runtime import command
root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument("--config",default="configs/gate_a.json");parser.add_argument("--execution-config");args=parser.parse_args()
execution=read_json(root/args.execution_config) if args.execution_config else None
scientific=read_json(root/args.config)
runtime=root/scientific.get("runtime_overlay","artifacts/training-bootstrap/runtime-v6")
out=root/scientific.get("preflight_dir","artifacts/training-bootstrap");out.mkdir(parents=True,exist_ok=True)
cluster=runtime/"recipe/humanlm/cluster_config.sh"
cluster.write_text("export ENV_FILE=/dev/null\nexport DATASET_DIR=/cache/data\nexport MODEL_PATH=/cache/models/qwen3-8b\nexport CACHE_DIR=/cache/verl_cache\nexport OUTPUT_DIR=/cache/runs/gate-a-opinion-20261127\n")
shim=out/"shim";shim.mkdir(exist_ok=True)
capture=out/"launcher_args.json"
script="#!/bin/bash\nif [[ \"$1\" == '-m' && \"$2\" == 'verl.trainer.main_ppo' ]]; then\n exec "+str(root/".venv/bin/python")+" -c 'import sys,json;from pathlib import Path;Path("+repr(str(capture))+").write_text(json.dumps(sys.argv[3:]))' \"$@\"\nelse\n exec "+str(root/".venv/bin/python")+" \"$@\"\nfi\n"
# Avoid shell nesting of a Python string literal: pass destination through environment.
script=script.replace("Path("+repr(str(capture))+")","Path(__import__(\"os\").environ[\"HUMANLM_ARGS_CAPTURE\"])")
(shim/"python3").write_text(script);(shim/"python3").chmod(0o700)
env={**os.environ,"PATH":str(shim)+":"+os.environ["PATH"],"HUMANLM_ARGS_CAPTURE":str(capture)}
subprocess.run(command(scientific,execution=execution),cwd=runtime,env=env,check=True,stdout=subprocess.DEVNULL)
args=read_json(capture)
with initialize_config_dir(config_dir=str(runtime/"verl/trainer/config"),version_base=None):
    cfg=compose(config_name="ppo_trainer",overrides=args)
    resolved=OmegaConf.to_container(cfg,resolve=True)
write_json(out/"resolved_config.json",resolved)
write_json(out/"preflight_identity.json",{"scientific_config_sha256":digest(scientific),"execution_sha256":digest(execution),"runtime":str(runtime)})
print(json.dumps({"algorithm":resolved["algorithm"]["adv_estimator"],
    "batch":resolved["data"]["train_batch_size"],"rollouts":resolved["actor_rollout_ref"]["rollout"]["n"],
    "resume":resolved["trainer"]["resume_mode"],"horizon":resolved["trainer"]["total_training_steps"],
    "validation_size":resolved["data"]["val_size"]},indent=2))
