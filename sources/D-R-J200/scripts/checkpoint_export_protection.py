"""Protect native checkpoint sources with Pod-only hardlinks until verified export."""
import os, shutil, time, json, fcntl
from pathlib import Path
from humanlm_project.checkpoint_retention import checkpoint_files
from humanlm_project.research_export import export as native_export
from humanlm_project.io import write_json

def _validate(path, world):
    files=checkpoint_files(path,world)
    if any(not p.is_file() or p.is_symlink() or p.stat().st_size==0 for p in files):
        raise RuntimeError("Incomplete checkpoint source: "+str(path))
    if any(p.is_symlink() for p in path.rglob("*")):
        raise RuntimeError("Checkpoint source contains symlink")

def _pin_checkpoint_locked(config,step):
    base=Path(config["resources"]["storage_root"])/"runs"/config["run_id"]
    source=base/f"global_step_{step}"
    pin=base/".evaluation_sources"/f"global_step_{step}"
    if pin.resolve().parent!= (base/".evaluation_sources").resolve():
        raise RuntimeError("Unsafe pin path")
    world=len(config["resources"]["gpu_ids"])
    if not pin.exists():
        _validate(source,world)
        pin.parent.mkdir(parents=True,exist_ok=True)
        shutil.copytree(source,pin,copy_function=os.link)
    _validate(pin,world)
    write_json(pin.parent/f"pin_{step}.json",{"step":step,"run_id":config["run_id"],"source":str(source),"pin":str(pin),"hardlinks":True,"time":time.time(),"release_condition":"Verified native export receipt and exported weights exist"})
    return source,pin

def pin_checkpoint(config,step,*,skip_if_exported=False):
    base=Path(config["resources"]["storage_root"])/"runs"/config["run_id"]
    directory=base/".evaluation_sources"
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/f"pin_{step}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if skip_if_exported and (base/f"export_verification_step_{step}.json").exists():return None
        return _pin_checkpoint_locked(config,step)

def protected_export(config,bindings,auth,step,destination):
    source,pin=pin_checkpoint(config,step)
    # Relink only missing entries if native keep1 already removed the original namespace.
    for item in sorted(pin.rglob("*")):
        target=source/item.relative_to(pin)
        if item.is_dir():
            target.mkdir(parents=True,exist_ok=True)
        elif not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True);os.link(item,target)
        elif item.stat().st_ino!=target.stat().st_ino:
            raise RuntimeError("Checkpoint source conflict; protected copy retained")
    dest=Path(destination);base=source.parent
    if dest.exists():
        if dest.is_symlink() or dest.resolve().parent!=base.resolve():
            raise RuntimeError("Unsafe incomplete export path")
        quarantine=dest.with_name(dest.name+".incomplete-"+str(time.time_ns()))
        dest.rename(quarantine)
    receipt=native_export(config,bindings,auth,step,dest)
    if receipt.get("status")!="passed" or not (base/f"export_verification_step_{step}.json").exists():
        raise RuntimeError("Export not verified; protected source retained")
    shutil.rmtree(pin)
    write_json(pin.parent/f"released_{step}.json",{"step":step,"time":time.time(),"verified_export":str(dest),"raw_source_released_after_verified_export":True})
    return receipt
