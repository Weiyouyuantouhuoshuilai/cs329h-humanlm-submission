"""CPU preparation by default. Paid execution requires a separate exact-config authorization."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
from humanlm_project.io import read_json,digest
from humanlm_project.credentials import load_project_env
ROOT=Path(__file__).resolve().parents[1]
from humanlm_project.training_runtime import require_authorization
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/gate_a.json");p.add_argument("--detach",action="store_true");p.add_argument("--execution-config");p.add_argument("--restart-at",type=int);p.add_argument("--probe",action="store_true");p.add_argument("--execute",action="store_true");p.add_argument("--resume");p.add_argument("--stop-step",type=int,default=2)
    args=p.parse_args();cfg=read_json(ROOT/args.config)
    bootstrap=ROOT/cfg.get("preflight_dir","artifacts/training-bootstrap")
    execution=read_json(ROOT/args.execution_config) if args.execution_config else None
    if execution:
        from humanlm_project.training_runtime import require_execution_limits
        require_execution_limits(cfg,execution)
    if args.restart_at is not None and (args.resume or not 1<=args.restart_at<args.stop_step):raise ValueError("Invalid restart boundary")
    if not 1 <= args.stop_step <= cfg["execution_stop_step"]:raise ValueError("Stop step outside approved range")
    from humanlm_project.training_runtime import command
    print(json.dumps({"config_sha256":digest(cfg),"requested_stop_step":args.stop_step,"status":cfg["status"],"command_in_container":command(cfg,resume=args.resume,execution=execution),
        "budget_request":cfg["budget_request"],"methodology_pending":cfg["methodology_pending"]},indent=2))
    if not args.execute:return
    require_authorization(cfg,ROOT/cfg["authorization_file"])
    from humanlm_project.training_runtime import binding_fingerprint
    binding_hash=binding_fingerprint(ROOT,cfg,execution)
    env=load_project_env(ROOT,required=("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET","OPENROUTER_API_KEY"))
    if not args.probe:
        import modal
        from humanlm_project.training_runtime import require_remaining_invocation
        volume=modal.Volume.from_name("cs329h-humanlm-training",create_if_missing=False,version=2)
        try:state=json.loads(b"".join(volume.read_file(f"/runs/{cfg['run_id']}/invocations.json")))
        except FileNotFoundError:state=None
        require_remaining_invocation(cfg,state,execution=execution)
        from humanlm_project.training_runtime import require_remote_probe
        require_remote_probe(bootstrap/"modal_cpu_probe.json",binding_hash)
    os.environ["HUMANLM_SCIENTIFIC_CONFIG"]=str((ROOT/args.config).resolve())
    if args.execution_config:os.environ["HUMANLM_EXECUTION_CONFIG"]=str((ROOT/args.execution_config).resolve())
    os.environ["HUMANLM_REQUESTED_RESUME"]=args.resume or ""
    os.environ["HUMANLM_REQUESTED_STOP"]=str(args.stop_step)
    os.environ["HUMANLM_RESTART_AT"]=str(args.restart_at) if args.restart_at else ""
    subprocess.run([sys.executable,"scripts/modal_cli.py","run"]+(["--detach"] if args.detach else [])+["infra/modal_train.py"]+(["--probe"] if args.probe else []),cwd=ROOT,env=os.environ.copy(),check=True)
    if args.probe:
        from humanlm_project.io import write_json
        path=bootstrap/"modal_cpu_probe.json"
        result=read_json(path);result["binding_fingerprint"]=binding_hash
        write_json(path,result)
if __name__=="__main__":main()

