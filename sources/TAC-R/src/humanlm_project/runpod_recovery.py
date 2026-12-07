"""Sealed, checksummed full-state recovery snapshots. No cloud credentials required."""
import hashlib, os, re, shutil, time
from pathlib import Path
from .io import read_json, write_json, digest
from .checkpoint_retention import checkpoint_files

def sha(path):
    with Path(path).open("rb") as stream: return hashlib.file_digest(stream,"sha256").hexdigest()

def check_checkpoint(run, step, cfg):
    run=Path(run); checkpoint=run/f"global_step_{step}"
    if read_json(run/"config.json") != cfg: raise RuntimeError("Cross-run/config restore forbidden")
    if not 0 < step <= cfg["schedule_horizon_steps"]: raise ValueError("Checkpoint step outside run")
    missing=[str(p.relative_to(run)) for p in checkpoint_files(checkpoint,int(cfg["gpu_count"])) if not p.is_file() or p.stat().st_size==0]
    if missing: raise RuntimeError("Incomplete model/optimizer/RNG/dataloader checkpoint: "+str(missing))
    return checkpoint

def seal(run, destination, step, cfg, source_sha):
    run=Path(run).resolve(); dest=Path(destination).resolve(); checkpoint=check_checkpoint(run,step,cfg)
    if dest==run or run in dest.parents or dest in run.parents: raise ValueError("Snapshot must be outside live run")
    if dest.exists(): return verify(dest,cfg,source_sha)
    if int((run/"latest_checkpointed_iteration.txt").read_text()) < step: raise RuntimeError("Checkpoint not committed by trainer")
    # Staging is not published until every file is sealed; shards are immutable after save.
    staging=dest.with_name(dest.name+".partial")
    if staging.exists(): raise RuntimeError("Incomplete snapshot exists; inspect before retry")
    staging.mkdir(parents=True); payload=staging/"run"; payload.mkdir()
    def link_or_copy(src, dst):
        try: os.link(src,dst)
        except OSError: shutil.copy2(src,dst)
    shutil.copytree(checkpoint,payload/checkpoint.name,copy_function=link_or_copy)
    required=["config.json","runpod_identity.json","resolved_continuation.json","api_budget.json"]
    for name in required:
        if not (run/name).is_file(): raise RuntimeError("Required continuation metadata missing: "+name)
    for source in run.iterdir():
        if source.is_symlink(): continue
        if source.is_file() and source.suffix in (".json",".jsonl",".log",".csv",".txt") and source.name not in ("trainer_pid.json","latest_checkpointed_iteration.txt"):
            if source.name=="api_budget.json":
                from .budget import Ledger
                write_json(payload/source.name,Ledger(source).snapshot())
            else: shutil.copy2(source,payload/source.name)
        elif source.is_dir() and source.name in ("judge_raw",): shutil.copytree(source,payload/source.name)
        elif source.is_dir() and re.fullmatch(r"export_step_\d+",source.name):
            number=int(source.name.rsplit("_",1)[1]); proof=run/f"export_verification_step_{number}.json"
            if proof.exists() and read_json(proof).get("status")=="passed":shutil.copytree(source,payload/source.name,copy_function=link_or_copy)
    (payload/"latest_checkpointed_iteration.txt").write_text(str(step))
    manifest={"format":1,"run_id":cfg["run_id"],"step":step,"world_size":cfg["gpu_count"],"config_sha256":digest(cfg),"source_sha256":source_sha,"sealed_unix":time.time(),"requires_cost_reconciliation_after_unplanned_loss":True,
        "files":{str(p.relative_to(staging)):{"bytes":p.stat().st_size,"sha256":sha(p)} for p in sorted(payload.rglob("*")) if p.is_file()}}
    write_json(staging/"recovery_manifest.json",manifest); staging.rename(dest)
    return {"snapshot":str(dest),"step":step,"files":len(manifest["files"]),"bytes":sum(v["bytes"] for v in manifest["files"].values())}

def verify(snapshot, cfg=None, source_sha=None):
    root=Path(snapshot).resolve(); manifest=read_json(root/"recovery_manifest.json")
    if cfg is not None and (manifest["config_sha256"]!=digest(cfg) or manifest["world_size"]!=cfg["gpu_count"]): raise RuntimeError("Recovery config/world-size mismatch")
    if source_sha is not None and manifest["source_sha256"]!=source_sha:raise RuntimeError("Recovery source mismatch")
    for relative, expected in manifest["files"].items():
        p=root/relative
        if p.is_symlink() or not p.resolve().is_relative_to(root):raise RuntimeError("Unsafe recovery path")
        if not p.is_file() or p.stat().st_size!=expected["bytes"] or sha(p)!=expected["sha256"]:raise RuntimeError("Recovery checksum failed: "+relative)
    if cfg is not None: check_checkpoint(root/"run",manifest["step"],cfg)
    return {"status":"passed","step":manifest["step"],"files":len(manifest["files"]),"snapshot":str(root)}

def restore(snapshot, run, cfg, source_sha):
    result=verify(snapshot,cfg,source_sha); dest=Path(run)
    if dest.exists():raise RuntimeError("Restore destination already exists; never overwrite a live run or newer cost ledger")
    dest.parent.mkdir(parents=True,exist_ok=True)
    staging=dest.with_name(dest.name+".restore-partial")
    if staging.exists():raise RuntimeError("Interrupted restore exists; inspect first")
    shutil.copytree(Path(snapshot)/"run",staging)
    # Verify again after transfer/copy, before exposing it as a resumable run.
    manifest=read_json(Path(snapshot)/"recovery_manifest.json")
    for relative,expected in manifest["files"].items():
        if sha(staging/Path(relative).relative_to("run"))!=expected["sha256"]:raise RuntimeError("Restored file checksum mismatch")
    staging.rename(dest)
    write_json(dest/"restore_receipt.json",{**result,"restored_unix":time.time(),"cost_reconciliation_required":True})
    return {**result,"restored_run":str(dest)}
