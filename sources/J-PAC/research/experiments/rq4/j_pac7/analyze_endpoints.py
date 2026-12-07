"""CPU-only J-PAC-7 endpoint comparisons using the existing paired bootstrap."""
import argparse,collections,fcntl,hashlib,json,statistics
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"src"))
from humanlm_project.io import read_json,read_jsonl,digest,write_json
from humanlm_project.protocol import STATES
from humanlm_project.research_analysis import paired_response_difference
from humanlm_project.rq4.j_pac7.launch import PANEL
from humanlm_project.rq4.j_pac7.runtime import ROOT,RUN_ID
from humanlm_project.rq4.j_pac7.sampling import EVAL_STEPS
def maps(rows):
 m=collections.defaultdict(dict);direct=collections.defaultdict(dict)
 for r in rows:
  if r.get("status")!="ok":continue
  sid=r["sample_id"];metric=r["metric"];v=r["scores"]
  if metric=="response":m["R"][sid]=v["response"]
  elif metric=="response_states":
   for dim in STATES:
    if dim in v:m["S/"+dim][sid]=v[dim]
   if all(dim in v for dim in STATES):m["S"][sid]=statistics.mean(v[dim] for dim in STATES)
  elif metric.startswith("direct_"):
   dim=metric[len("direct_"):]
   if dim in v:m["D/"+dim][sid]=v[dim];direct[sid][dim]=v[dim]
 for sid,v in direct.items():
  if all(dim in v for dim in STATES):m["D"][sid]=statistics.mean(v[dim] for dim in STATES)
 return dict(m)
def project(v):
 return [{"sample_id":sid,"metric":"response","status":"ok","scores":{"response":score}} for sid,score in v.items()]
def compare(a,b,metric,samples):
 result=paired_response_difference(project(a[metric]),project(b[metric]),samples)
 paired=set(a[metric])&set(b[metric])
 result["left_paired_mean"]=statistics.mean(a[metric][s] for s in paired) if paired else None
 result["right_paired_mean"]=statistics.mean(b[metric][s] for s in paired) if paired else None
 if metric in ("R","S","D"):
  posts=[{**s,"user_id":s["post_id"]} for s in samples]
  result["post_cluster_95_ci"]=paired_response_difference(project(a[metric]),project(b[metric]),posts)["user_cluster_95_ci"]
 return result
def analyze(directory):
 cfg=read_json(directory/"config.json");assets=read_json(directory/"assets.json")
 samples=read_json(assets["validation_samples"])
 assert len(samples)==500 and digest(samples)==PANEL
 out=Path(ROOT)/"analysis/endpoints";out.mkdir(parents=True,exist_ok=True)
 with (out/"analysis.lock").open("a") as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  panels={};provenance={}
  def load(path,name):
   assert read_json(path/"samples.json")==samples
   manifest=read_json(path/"manifest.json")
   assert manifest["judges_sha256"]==cfg["science"]["judges_sha256"]
   panels[name]=maps(read_jsonl(path/"scores.jsonl"))
   provenance[name]={"path":str(path),"manifest_sha256":digest(manifest),"scores_sha256":hashlib.sha256((path/"scores.jsonl").read_bytes()).hexdigest()}
  base=Path(assets["base_eval"])
  for step in EVAL_STEPS:
   path=Path(ROOT)/"evaluations"/f"JPAC7-{step}"
   if not (path/"summary.json").exists():continue
   if step:
    model=read_json(path/"manifest.json")["model"]
    assert model["run_id"]==RUN_ID and model["step"]==step
   load(path,f"JPAC7-{step}")
   other=base.parent/f"Jorig{step}"
   if (other/"summary.json").exists():load(other,f"Jorig{step}")
  stamp=digest(provenance)
  if (out/"results.json").exists() and read_json(out/"results.json").get("input_fingerprint")==stamp:return
  comparisons={}
  for step in EVAL_STEPS:
   label=f"JPAC7-{step}"
   if label not in panels:continue
   refs=[f"Jorig{step}"]+([] if step==0 else ["JPAC7-0"])
   for ref in refs:
    if ref not in panels:continue
    comparisons[label+"_minus_"+ref]={k:compare(panels[label],panels[ref],k,samples) for k in panels[label] if k in panels[ref]}
  means={name:{k:{"mean":statistics.mean(z.values()),"n":len(z)} for k,z in m.items()} for name,m in panels.items()}
  result={"input_fingerprint":stamp,"panel_n":500,"means":means,"comparisons":comparisons,"provenance":provenance,"new_model_or_Judge_calls":0,"limits":["Single training seed","Exploratory nominal95% user-cluster intervals;5000 draws,seed329;no multiplicity correction","Missing is not zero","Training reward/PAC allocation and fixed-panel validation are separate"]}
  write_json(out/"results.json",result)
  lines=["# J-PAC-7 versus J-orig: fixed500 endpoints","","No new model or Judge calls; same original500. Missing is not zero.","","|Model|Metric|Mean|Valid n|","|---|---|---:|---:|"]
  for label,m in means.items():
   for k,z in m.items():lines.append(f"|{label}|{k}|{z['mean']:.6f}|{z['n']}|")
  lines+=["","## Paired differences","","|Comparison|Metric|Delta|95% user-cluster CI|Paired n|","|---|---|---:|---|---:|"]
  for label,m in comparisons.items():
   for k,z in m.items():lines.append(f"|{label}|{k}|{z['difference_left_minus_right']:+.6f}|{z['user_cluster_95_ci']}|{z['paired_n']}|")
  lines+=["","Exploratory intervals, uncorrected multiple comparisons; training-seed and repeated-Judge uncertainty not measured.","PAC allocation/raw trajectories stay in the run pac_steps/pac_diagnostics; their training rewards are not validation alignment."]
  (out/"REPORT.md").write_text("\n".join(lines)+"\n")
  print(json.dumps({"completed_panels":list(panels),"analysis":str(out/"REPORT.md"),"new_model_or_Judge_calls":0}),flush=True)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--directory",required=True,type=Path)
 analyze(p.parse_args().directory)
if __name__=="__main__":main()
