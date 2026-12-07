"""Pod-only lightweight pinning, independent of desktop and evaluation scheduler."""
import pathlib,sys,json,time,os,traceback
C=pathlib.Path("/workspace/jcn-closed-control")
P=pathlib.Path("/workspace/cs329h-research-closed-dpsync-20261203")
sys.path[:0]=[str(C),str(P/"src")]
from checkpoint_export_protection import pin_checkpoint
from humanlm_project.io import read_json,write_json
while True:
    auth=read_json(C/"stage.json")
    if not auth.get("approved") or time.time()>auth["deadline_unix"]:break
    status={"pid":os.getpid(),"time":time.time(),"pinned":[],"errors":[]}
    try:
        requested=read_json(C/"evaluation-watch.json")["requested"]
        for role,steps in requested.items():
            cfg=read_json(C/(role+".json"));base=pathlib.Path(cfg["resources"]["storage_root"])/"runs"/cfg["run_id"]
            latest=base/"latest_checkpointed_iteration.txt"
            if not latest.exists():continue
            committed=int(latest.read_text())
            for step in steps:
                if step>committed or (base/f"export_verification_step_{step}.json").exists():continue
                source=base/f"global_step_{step}";pin=base/".evaluation_sources"/f"global_step_{step}"
                if not (source/"data.pt").exists() and not pin.exists():continue
                try:
                    result=pin_checkpoint(cfg,step,skip_if_exported=True)
                    if result is not None:status["pinned"].append([role,step])
                except Exception as exc:
                    status["errors"].append({"role":role,"step":step,"error":str(exc)[:240]})
        write_json(C/"checkpoint-pin-guardian.json",status)
    except Exception as exc:
        status["errors"].append({"error":str(exc)[:240]});write_json(C/"checkpoint-pin-guardian.json",status)
    time.sleep(5)
