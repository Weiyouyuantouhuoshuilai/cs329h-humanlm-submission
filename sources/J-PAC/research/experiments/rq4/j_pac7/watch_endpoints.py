"""Watch J-PAC-7's saved endpoints; evaluations run in isolated CPU processes."""
import argparse,json,os,subprocess,sys,time,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"src"))
from humanlm_project.io import read_json,write_json,digest
from humanlm_project.rq4.j_pac7.launch import load_prepared,evaluation_policy
from humanlm_project.rq4.j_pac7.runtime import ROOT,RUN_ID
from humanlm_project.research_runtime import compile_launch
from humanlm_project.research_execution import authorize
STEPS=(0,25,75,125,175,200)
def prune_completed_exports(run,control):
 for step in (25,75,125,175):
  target=Path(ROOT)/"evaluations"/f"JPAC7-{step}"
  export=run/f"export_step_{step}"
  if not export.exists() or not (target/"summary.json").exists():continue
  if not (target/"generation_result.json").exists():continue
  receipt=read_json(run/f"export_verification_step_{step}.json")
  if read_json(target/"manifest.json")["model"]!=receipt["model"]:raise RuntimeError("Export/evaluation model identity differs")
  assert not export.is_symlink() and export.resolve()==run.resolve()/f"export_step_{step}"
  size=sum(p.stat().st_size for p in export.rglob("*") if p.is_file())
  shutil.rmtree(export)
  write_json(control/f"evaluated-export-{step}-pruned.json",{"step":step,"bytes_removed":size,"time":time.time(),"retained":"raw generations/scores/receipts; full step50 and final200","new_model_or_Judge_calls":0})
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--directory",required=True,type=Path)
 p.add_argument("--authorization",required=True,type=Path)
 a=p.parse_args()
 cfg,b,assets=load_prepared(a.directory)
 auth=read_json(a.authorization)
 spec=compile_launch(cfg,b)
 authorize(auth,action=f"j-pac7-evaluation/{RUN_ID}",identity=digest(evaluation_policy(spec)))
 project=Path(b["project_root"]);run=Path(ROOT)/"runs"/RUN_ID
 entry=project/"research/experiments/rq4/j_pac7/entry.py"
 sys.path.insert(0,str(project/"scripts"))
 from checkpoint_export_protection import pin_checkpoint
 active={};finished=set()
 env={**os.environ,"CUDA_VISIBLE_DEVICES":"","HUMANLM_COMPUTE_BACKEND":"runpod","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"}
 def evaluate(step):
  label=f"JPAC7-{step}"
  with (a.directory/f"evaluation-{step}.log").open("a") as log:
   result=subprocess.run([sys.executable,str(entry),"evaluate","--directory",str(a.directory),"--authorization",str(a.authorization),"--step",str(step)],cwd=project,env=env,stdout=log,stderr=subprocess.STDOUT)
  if result.returncode:raise RuntimeError(f"{label} failed; raw outputs/checkpoint retained; inspect evaluation-{step}.log")
  subprocess.run([sys.executable,str(entry.with_name("analyze_endpoints.py")),"--directory",str(a.directory)],cwd=project,env=env,check=True)
  return step
 with ThreadPoolExecutor(max_workers=3) as pool:
  while True:
   if time.time()>=auth["deadline_unix"]:raise RuntimeError("Stage deadline reached; no new evaluations")
   for step,future in list(active.items()):
    if future.done():
     future.result();finished.add(step);del active[step]
   for step in STEPS:
    target=Path(ROOT)/"evaluations"/f"JPAC7-{step}"
    if (target/"summary.json").exists():finished.add(step)
    if step in finished or step in active:continue
    marker=run/"latest_checkpointed_iteration.txt"
    if step:
     if not marker.exists() or int(marker.read_text())<step:continue
     if not (run/f"export_verification_step_{step}.json").exists():pin_checkpoint(cfg,step,skip_if_exported=True)
    active[step]=pool.submit(evaluate,step)
   prune_completed_exports(run,a.directory)
   write_json(a.directory/"evaluation-watch-state.json",{"updated_unix":time.time(),"completed":sorted(finished),"running":sorted(active),"same_fixed500":True})
   if len(finished)==len(STEPS):break
   time.sleep(10)
if __name__=="__main__":main()
