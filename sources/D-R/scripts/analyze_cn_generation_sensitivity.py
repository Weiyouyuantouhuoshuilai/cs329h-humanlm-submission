"""Offline response-format sensitivity; primary fixed500 results remain unchanged."""
import sys,json,pathlib,statistics,hashlib
from jcn_common import R,DATA,setup
setup()
from humanlm_project.io import read_json,read_jsonl,write_json
from humanlm_project.research_analysis import paired_response_difference
label=sys.argv[1] if len(sys.argv)>1 else "C25"
assert label in ["C25","C50","C100","N25","N50","N100"]
left=pathlib.Path("/workspace/humanlm-cache/research/evaluations")/label
right_label="B" if label.startswith("C") else "A"
right=DATA/"B500-statev1"/right_label
def load(d):
 scores={x["sample_id"]:x["scores"]["response"] for x in read_jsonl(d/"scores.jsonl") if x.get("status")=="ok" and x["metric"]=="response"}
 gs={x["sample_id"]:x for x in read_jsonl(d/"generations.jsonl") if x["task"]=="response"}
 return scores,gs
a,ga=load(left);b,gb=load(right);pairs=sorted(set(a)&set(b))
def valid(g):return g.get("parsed",{}).get("strict_format_valid") is True and g.get("finish_reason")!="length"
clean=[s for s in pairs if valid(ga[s]) and valid(gb[s])]
other=sorted(set(pairs)-set(clean))
samples=read_json(DATA/"inputs/validation500/samples.json")
def rows(values,ids):return [{"sample_id":s,"metric":"response","status":"ok","scores":{"response":values[s]}} for s in ids]
conditional=paired_response_difference(rows(a,clean),rows(b,clean),[s for s in samples if s["sample_id"] in set(clean)])
result={"comparison":label+"_minus_"+right_label,"primary_n":len(pairs),"primary_R_difference":statistics.mean(a[s]-b[s] for s in pairs),"both_strict_and_not_truncated_n":len(clean),"conditional_clean_R":conditional,"excluded_union_n":len(other),"excluded_sum_of_paired_R_differences":sum(a[s]-b[s] for s in other),"excluded_contribution_to_primary_difference":sum(a[s]-b[s] for s in other)/len(pairs),"primary_sum_of_paired_R_differences":sum(a[s]-b[s] for s in pairs),"posthoc_sensitivity_not_causal":True,"primary_fixed500_unchanged":True,"new_model_calls":0,"new_Judge_calls":0,"code_sha256":hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),"source_sha256":{str(d/f):hashlib.sha256((d/f).read_bytes()).hexdigest() for d in [left,right] for f in ["scores.jsonl","generations.jsonl"]}}
out=DATA/"analysis"/(label+"_generation_sensitivity.json");write_json(out,result)
print(json.dumps({k:v for k,v in result.items() if k!="source_sha256"}))
