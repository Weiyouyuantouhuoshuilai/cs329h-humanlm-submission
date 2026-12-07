"""Free regression checks: gateway429 is not a paid Judge/parse attempt."""
import sys,pathlib,tempfile,importlib.util,json
sys.path.insert(0,"/workspace/cs329h-research-jcn-20261203/src")
spec=importlib.util.spec_from_file_location("humanlm_project.research_scoring_transport","/workspace/jcn-control/research_scoring_transport.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
job={"score_key":"case1","identity":{"fixture":1},"generation":{"sample_id":"sample1","task":"response","status":"generated","parsed":{"value":"candidate"}},"sample":{"completion":"reference"},"metric":"response"}
m.score_jobs=lambda *a:[job.copy()]
m.scoring_prompt=lambda *a,**k:"fixture"
m.parse_result=lambda raw,job:{"response":0.7}
manifest={"protocol":{"split":"validation"},"model_identity":"fixture-model"}
class RateLimitRejected(RuntimeError):pass
class BudgetExceeded(RuntimeError):pass
def run(out,complete):
 return m.score_existing(manifest,[],[],[],{},recipe=pathlib.Path("."),out=out,complete=complete,max_attempts=5)
with tempfile.TemporaryDirectory(dir="/workspace/jcn-control") as tmp:
 root=pathlib.Path(tmp);n=[0]
 def transient(*args):
  n[0]+=1
  if n[0]<=6:raise RateLimitRejected()
  return "valid"
 s=run(root/"transient",transient);assert s["accepted"]==1 and n[0]==7
 def no_rescore(*args):raise AssertionError("Already accepted score called Judge again")
 assert run(root/"transient",no_rescore)["accepted"]==1
 n=[0]
 def interrupted(*args):
  n[0]+=1
  if n[0]<=5:raise RateLimitRejected()
  raise BudgetExceeded()
 try:run(root/"legacy",interrupted)
 except BudgetExceeded:pass
 else:raise AssertionError("Deadline/budget stop was swallowed")
 assert run(root/"legacy",lambda *a:"valid")["accepted"]==1
 n=[0]
 def invalid(*args):n[0]+=1;raise ValueError("Malformed real model return")
 s=run(root/"bad",invalid);assert s["accepted"]==0 and s["missing"]==1 and n[0]==5
print(json.dumps({"passed":["six unexecuted429 then valid score","accepted score reused without a call","legacy five429 recover after budget stop","true parse/transport failures retain five-attempt ceiling"],"new_model_calls":0,"new_Judge_calls":0}))
