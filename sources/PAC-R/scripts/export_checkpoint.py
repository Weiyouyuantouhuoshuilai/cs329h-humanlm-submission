"""Export one saved comparison checkpoint using the existing bounded CPU merger."""
import argparse,os,subprocess,sys
from pathlib import Path
from humanlm_project.io import read_json
from humanlm_project.training_runtime import require_authorization
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument("--config",default="configs/blog_reproduction.proposed.json");p.add_argument("--step",type=int,required=True);a=p.parse_args()
cfg=read_json(root/a.config);require_authorization(cfg,root/cfg["authorization_file"])
if not 1<=a.step<=cfg["execution_stop_step"]:raise ValueError("Checkpoint outside authorized window")
os.environ["HUMANLM_SCIENTIFIC_CONFIG"]=str((root/a.config).resolve())
os.environ.pop("HUMANLM_EXECUTION_CONFIG",None)
subprocess.run([sys.executable,"scripts/modal_cli.py","run","infra/modal_checkpoint.py","--step",str(a.step)],cwd=root,env=os.environ.copy(),check=True)
