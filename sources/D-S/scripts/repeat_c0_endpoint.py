"""Independent C0/B repetition: frozen H states, fresh responses and scores."""
import os,sys,json,pathlib,time
os.environ["HUMANLM_RESEARCH_PROJECT"]="/workspace/cs329h-research-cn-20261203"
sys.path.insert(0,"/workspace/jcn-control")
from jcn_common import R,CTL,DATA,setup,generate,score,eval_auth
setup()
from humanlm_project.io import read_json,write_json
from humanlm_project.research_workflow import materialize
from humanlm_project.research_jobs import prepare_eval
from humanlm_project.research import H
bundle=DATA/"workflow-r2";plan=read_json(bundle/"workflow.json")
job=materialize(plan,bundle,next(n for n in plan["nodes"] if n["id"]=="C50-prepare"))
out=pathlib.Path("/workspace/humanlm-cache/research/evaluations/C0")
job.update(model={**H,"path":"/workspace/humanlm-cache/models/humanlm-opinion-175"},target="C0",output=str(out),reuse_generation_files=[])
a=read_json(CTL/"stage.json")
write_json(CTL/"C0-repeat-job.json",job)
if not (out/"manifest.json").exists():prepare_eval(job,a)
eval_auth(out)
write_json(CTL/"C0-repeat-state.json",{"phase":"fresh_modal_response_generation","started_unix":time.time(),"state_cache_reused":True,"B_responses_reused":False,"B_scores_reused":False,"sample_count":500})
generate(out,read_json("/workspace/humanlm-cache/models/humanlm-opinion-175.export_receipt.json"))
write_json(CTL/"C0-repeat-state.json",{"phase":"fresh_CPU_scoring","unix_time":time.time(),"sample_count":500})
summary=score(out)
write_json(CTL/"C0-repeat-state.json",{"phase":"complete","unix_time":time.time(),"summary":summary})
print(json.dumps(summary),flush=True)
