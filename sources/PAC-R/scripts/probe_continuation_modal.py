import sys,os,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'evaluation')]
from humanlm_project.credentials import load_project_env
from humanlm_project.io import read_json,write_json
from humanlm_project.budget import Ledger
load_project_env(ROOT,required=('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET'))
cfg=read_json(ROOT/'configs/continuation/opinion_550.json');ledger=Ledger(ROOT/cfg['preflight_dir']/'evaluation_gpu_budget.json',limit=100,reserve=0);ledger.reserve_cost('cpu-probe-550-v1',.2,'cpu-import-probe-upper')
import modal
from infra.modal_continuation import app,cpu_probe
with modal.enable_output(),app.run():result=cpu_probe.remote()
assert result['passed'] and result['gpu_count']==0;write_json(ROOT/cfg['preflight_dir']/'modal_cpu_probe.json',result);print(json.dumps(result))
