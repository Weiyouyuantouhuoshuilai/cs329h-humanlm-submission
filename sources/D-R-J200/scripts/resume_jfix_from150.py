"""Resume the unchanged J-fix science/runtime from complete checkpoint150."""
import os,sys,pathlib,json,time,traceback
R=pathlib.Path("/workspace/cs329h-research-jcn-20261203");C=pathlib.Path("/workspace/jcn-control")
sys.path[:0]=[str(R/"src"),str(R/"runtime"),str(R/"runtime/recipe")]
sys.path.insert(0,str(C))
from jcn_common import setup
setup();os.chdir(R)
from humanlm_project.io import read_json,write_json
from humanlm_project.research_execution import checkpoint_receipt,run_training
import humanlm_project.research_runtime as runtime
config=read_json(C/"J-fix.json");bindings=read_json(C/"J-fix.bindings.json");auth=read_json(C/"stage.json")
run=pathlib.Path(config["resources"]["storage_root"])/"runs"/config["run_id"]
identity=read_json(run/"research_run_identity.json");cp=run/"global_step_150"
statefile=C/"Jfix-resume150-state.json";started=time.time()
write_json(statefile,{"phase":"verifying_complete_checkpoint150","started_unix":started,"pid":os.getpid(),"discarded_uncheckpointed_steps":[151,158]})
receipt_path=C/"Jfix-checkpoint150-recovery-receipt.json"
receipt=read_json(receipt_path) if receipt_path.exists() else checkpoint_receipt(cp,world_size=4,science_sha256=identity["science_sha256"],runtime_sha256=identity["runtime_sha256"])
write_json(C/"Jfix-checkpoint150-recovery-receipt.json",receipt)
original_compile=runtime.compile_launch
wbid=config["run_id"]+"-resume150"
def observer_compile(*args,**kwargs):
 spec=original_compile(*args,**kwargs)
 spec["environment_template"].update(WANDB_RUN_ID=wbid,WANDB_RESUME="allow",WANDB_RUN_GROUP=config["run_id"])
 return spec
runtime.compile_launch=observer_compile
write_json(C/"Jfix-resume150-lineage.json",{"parent_run":config["run_id"],"resume_from":str(cp),"checkpoint_receipt":str(C/"Jfix-checkpoint150-recovery-receipt.json"),"discarded_uncheckpointed_steps":[151,158],"science_unchanged":True,"runtime_source_unchanged":True,"observer_only_overrides":{"WANDB_RUN_ID":wbid,"WANDB_RUN_GROUP":config["run_id"]},"old_WB_tail_not_overwritten":True,"started_unix":started})
p=read_json(C/"processes.json");old=dict(p["J-fix"])
p.setdefault("previous_Jfix_invocations",[]).append(old)
p["J-fix"].update(pid=os.getpid(),resume_from_step=150,resume_started_unix=started,wandb_run_id=wbid)
write_json(C/"processes.json",p)
write_json(statefile,{"phase":"starting_unchanged_training_from150","started_unix":started,"pid":os.getpid(),"wandb_run_id":wbid})
try:
 result=run_training(config,bindings,auth,read_json(run/"preflight.json"),resume=str(cp),resume_receipt=receipt)
 write_json(statefile,{"phase":"complete","finished_unix":time.time(),"receipt":result})
except BaseException as exc:
 write_json(statefile,{"phase":"failed","failed_unix":time.time(),"error_type":type(exc).__name__,"log":str(C/"Jfix-resume150.log")})
 raise
