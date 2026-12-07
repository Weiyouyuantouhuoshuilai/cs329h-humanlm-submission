"""CPU-only conditioned-response endpoint analysis; no model or Judge calls."""
import os,sys,json,time,ast,statistics,hashlib,fcntl,re
from pathlib import Path
from collections import defaultdict
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
os.environ.setdefault("HUMANLM_RESEARCH_PROJECT","/workspace/cs329h-d-response-20261204")
os.environ.setdefault("HUMANLM_RESEARCH_CONTROL","/workspace/d-response-native-control-20261204")
os.environ.setdefault("HUMANLM_RESEARCH_DATA","/workspace/humanlm-cache/research/d-response-native-20261204")
C=Path(os.environ["HUMANLM_RESEARCH_CONTROL"]); P=Path(os.environ["HUMANLM_RESEARCH_PROJECT"])
root=Path(os.environ["HUMANLM_RESEARCH_DATA"])
sys.path[:0]=[str(C),str(P/"src")]
from jcn_common import setup
setup()
from humanlm_project.io import digest
from humanlm_project.protocol import STATES
from humanlm_project.research_analysis import paired_response_difference
samples=json.loads((root/"inputs/validation500/samples.json").read_text())
posts=[{**s,"user_id":s["post_id"]} for s in samples]
source=ast.parse(Path(os.environ.get("HUMANLM_RESPONSE_ANALYSIS_HELPERS", "/workspace/d-state-native-control-20261204/analyze_jcn_endpoints.py")).read_text())
for node in source.body:
 if isinstance(node,ast.FunctionDef) and node.name in ("maps","project","contrast"):
  exec(compile(ast.Module(body=[node],type_ignores=[]),"existing_analysis_functions","exec"),globals())
def rows(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def load_panel(path):
 panel=json.loads((path/"samples.json").read_text())
 assert panel==samples, "Fixed500 content changed"
 return maps(rows(path/"scores.jsonl"))
def diagnostics(path):
 generated=rows(path/"generations.jsonl");out={}
 for task in ("response",*STATES):
  gs=[g for g in generated if g.get("task")==task]
  if not gs:continue
  valid=[g for g in gs if g.get("status")=="generated" and g.get("parsed",{}).get("value")]
  words=[len(re.findall(r"\S+",g["parsed"]["value"])) for g in valid]
  tokens=[g["output_tokens"] for g in gs if g.get("output_tokens") is not None]
  out[task]={"requested_outputs":len(gs),"valid_nonempty":len(valid),"invalid_or_empty":len(gs)-len(valid),
   "strict_format_valid":sum(g.get("parsed",{}).get("strict_format_valid") is True for g in gs),
   "parsed_word_mean":statistics.mean(words) if words else None,
   "parsed_word_median":statistics.median(words) if words else None,
   "parsed_word_p95":sorted(words)[min(len(words)-1,int(len(words)*.95))] if words else None,
   "over15_rate_valid":sum(w>15 for w in words)/len(words) if words else None,
   "over30_rate_valid":sum(w>30 for w in words)/len(words) if words else None,
   "output_token_mean":statistics.mean(tokens) if tokens else None,
   "truncated_count":sum(g.get("finish_reason")=="length" for g in gs)}
 return out

def save():
 outdir=root/"analysis/response_learner";outdir.mkdir(parents=True,exist_ok=True)
 panels={};provenance={}
 for step in (0,25,75,125,175,200):
  for part in ("R","D"):
   path=root/"evaluations"/f"Dresp{step}{part}"
   if not (path/"summary.json").exists():continue
   label=f"Dresp{step}{part}";panels[label]=load_panel(path)
   provenance[label]={"path":str(path),"manifest_sha256":digest(json.loads((path/"manifest.json").read_text())),
     "scores_sha256":hashlib.sha256((path/"scores.jsonl").read_bytes()).hexdigest(),
     "generations_sha256":hashlib.sha256((path/"generations.jsonl").read_bytes()).hexdigest(),
     "summary":json.loads((path/"summary.json").read_text())}
 stamp=hashlib.sha256(("diagnostics-v2:"+json.dumps(provenance,sort_keys=True)).encode()).hexdigest()
 old=outdir/"results.json"
 if old.exists() and json.loads(old.read_text()).get("input_fingerprint")==stamp:return
 means={name:{k:{"mean":statistics.mean(v.values()),"n":len(v)} for k,v in m.items()} for name,m in panels.items()}
 comparisons={}
 jroot=Path(os.environ.get("HUMANLM_RESPONSE_JORIG_EVALUATIONS","/workspace/humanlm-cache/research/weekend-original/evaluations"))
 for name,m in panels.items():
  step=int(name[5:-1]);part=name[-1]
  baselines={}
  if step and "Dresp0"+part in panels:baselines["conditional_step0" if part=="R" else "learner_step0"]=panels["Dresp0"+part]
  j=jroot/f"Jorig{step}"
  if (j/"summary.json").exists():baselines["Jorig"+str(step)]=load_panel(j)
  reference_root=os.environ.get("HUMANLM_RESPONSE_CONTROL_EVALUATIONS",str(root/"reference/D_response"))
  if reference_root:
   reference=Path(reference_root)/name
   if (reference/"scores.jsonl").exists():
    candidate_profiles={digest(r["score_identity"]["judge"]) for r in rows(Path(provenance[name]["path"])/"scores.jsonl") if r.get("score_identity",{}).get("judge")}
    reference_profiles={digest(r["score_identity"]["judge"]) for r in rows(reference/"scores.jsonl") if r.get("score_identity",{}).get("judge")}
    if len(candidate_profiles)==1 and candidate_profiles==reference_profiles:
     baselines["ordinary_D_response"]=load_panel(reference)
  for label,b in baselines.items():
   comparisons[name+"_minus_"+label]={k:contrast(m,b,k) for k in m if k in b}
 predictor=Path(os.environ.get("HUMANLM_RESPONSE_PREDICTOR_EVALUATION","/workspace/humanlm-cache/research/d-native-20261204/evaluations/Dstate200"))
 pm=load_panel(predictor)
 frozen={k:{"mean":statistics.mean(v.values()),"n":len(v)} for k,v in pm.items() if k=="D" or k.startswith("D/")}
 v={"input_fingerprint":stamp,"updated_unix":time.time(),"same_fixed_panel_size":500,
    "eligibility":json.loads((C/"requested-panel500.json").read_text()),"means":means,
    "comparisons":comparisons,"generation_diagnostics":{name:diagnostics(Path(p["path"])) for name,p in provenance.items()},"frozen_D200_predictor_direct_D":frozen,"provenance":provenance,
    "new_model_or_Judge_calls":0,
    "metric_semantics":{"R_S":"learner conditioned on frozen D200 six-state predictions",
       "learner_D":"independent unconditioned six-state diagnostic of response learner; not frozen predictor",
       "frozen_predictor_D":"fixed D200 predictor; unchanged during response training"},
    "limits":["Single training seed","Nominal exploratory user-cluster 95% intervals; no multiplicity correction",
       "Overlong cases remain in the requested panel and are not replaced; missing scores are not zero",
       "Native J and conditional D prompts differ by intended experimental treatment"]}
 (outdir/"results.json").write_text(json.dumps(v,indent=2)+"\n")
 lines=["# D response learner: fixed500 endpoint results","",
  "R/S: conditioned learner. Learner D: independent native state diagnostic. Frozen D200 predictor is unchanged.",
  "The fixed panel keeps overlong cases as missing without replacement.",
  "All raw outputs and provenance stay on Pod. No new Judge or model calls for this analysis.","",
  "|Endpoint|Metric|Mean|Valid n|","|---|---|---:|---:|"]
 for name,m in means.items():
  for k,z in m.items():lines.append(f"|{name}|{k}|{z['mean']:.6f}|{z['n']}|")
 lines+=["","## Paired changes","","|Comparison|Metric|Delta|95% user-cluster CI|Paired n|","|---|---|---:|---|---:|"]
 for name,m in comparisons.items():
  for k,z in m.items():lines.append(f"|{name}|{k}|{z['difference_left_minus_right']:+.6f}|{z['user_cluster_95_ci']}|{z['paired_n']}|")
 lines+=["","## Generation length and format","","|Endpoint|Task|Mean words|Median|P95|Valid/nonempty|Truncated|","|---|---|---:|---:|---:|---:|---:|"]
 for name,mm in v["generation_diagnostics"].items():
  for task,z in mm.items():lines.append(f"|{name}|{task}|{z['parsed_word_mean']}|{z['parsed_word_median']}|{z['parsed_word_p95']}|{z['valid_nonempty']}|{z['truncated_count']}|")
 lines+=["","Exploratory intervals; single training seed; bootstrap excludes training-seed uncertainty.",
 "Frozen predictor D200 direct D: "+str(frozen.get("D"))]
 (outdir/"REPORT.md").write_text("\n".join(lines)+"\n")
 print(json.dumps({"analysis_updated":list(panels),"means":means}),flush=True)
def main():
 lock=(C/"analysis-watch.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while time.time()<json.loads((C/"stage.json").read_text())["deadline_unix"]:
  save()
  if all((root/"evaluations"/f"Dresp{s}{p}"/"summary.json").exists() for s in (0,25,75,125,175,200) for p in ("R","D")):break
  time.sleep(20)
if __name__=="__main__":main()
