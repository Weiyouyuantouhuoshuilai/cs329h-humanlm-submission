"""Keep recent complete training states; preserve comparison weights before pruning."""
import re,shutil
from pathlib import Path
from .io import read_json,append_jsonl,write_json

def checkpoint_files(path,world_size):
    path=Path(path)
    return [path/"actor"/f"{kind}_world_size_{world_size}_rank_{rank}.pt" for kind in ("model","optim","extra_state") for rank in range(world_size)]+[path/"data.pt"]

def prune_training_states(run_dir,world_size,comparison_steps,keep=2):
    out=Path(run_dir).resolve();complete=[];removed=[];preserved=[]
    for child in out.iterdir():
        m=re.fullmatch(r"global_step_(\d+)",child.name)
        if not m or not child.is_dir() or child.is_symlink():continue
        if child.resolve().parent!=out:raise RuntimeError("Unsafe checkpoint retention path")
        if all(p.is_file() and p.stat().st_size>0 for p in checkpoint_files(child,world_size)):
            complete.append((int(m.group(1)),child))
    complete.sort()
    for step,path in complete[:-keep] if len(complete)>keep else []:
        proof=out/f"export_verification_step_{step}.json"
        required=step in comparison_steps
        if required and (not proof.exists() or read_json(proof).get("status")!="passed" or not (out/f"export_step_{step}/model.safetensors.index.json").is_file()):
            preserved.append(step);continue
        if path.resolve().parent!=out or path.name!=f"global_step_{step}":raise RuntimeError("Unsafe checkpoint deletion")
        shutil.rmtree(path);removed.append(step)
        append_jsonl(out/"retention_events.jsonl",{"removed_full_state":step,"verified_comparison_export":required,"retained_latest_complete_states":[n for n,_ in complete[-keep:]]})
    result={"removed_full_states":removed,"preserved_unverified_comparison_states":preserved,"latest_complete_states":[n for n,_ in complete[-keep:]]}
    write_json(out/"retention_snapshot.json",result)
    return result
