"""One-off Gate A retention: archive small step2 evidence, keep full states3/8 and all exports."""
import json
from pathlib import Path, PurePosixPath
import modal
from humanlm_project.credentials import load_project_env
from humanlm_project.io import read_json,write_json
ROOT=Path(__file__).resolve().parents[1]
load_project_env()
v=modal.Volume.from_name("cs329h-humanlm-training",create_if_missing=False,version=2)
base="/runs/gate-a-opinion-20261127"
def read(name):return b"".join(v.read_file(base+"/"+name))
for step in (2,8):
    audit=json.loads(read(f"checkpoint_audit_step_{step}.json"))
    if audit["export_status"]!="passed":raise RuntimeError("Export incomplete")
if read("latest_checkpointed_iteration.txt").strip()!=b"8":raise RuntimeError("Unexpected latest state")
for kind in ("model","optim","extra_state"):
    for rank in range(8):
        path=f"{base}/global_step_8/actor/{kind}_world_size_8_rank_{rank}.pt"
        if not v.listdir(path):raise RuntimeError("Incomplete step8 state")
expected=(ROOT/"external/humanlm/humanlm_train/verl-recipe-humanlm/humanlm/chat_templates/qwen3_multi_role_template_think.jinja").read_bytes()
for name in ("global_step_8/actor/huggingface/chat_template.jinja","export_step_8/chat_template.jinja"):
    if read(name)!=expected:raise RuntimeError("Tokenizer template mismatch")
archive=ROOT/"artifacts/training-bootstrap/retired_step_2";archive.mkdir(parents=True,exist_ok=True)
for name in ["data.pt"]+[f"actor/extra_state_world_size_8_rank_{i}.pt" for i in range(8)]:
    dst=archive/name;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(read("global_step_2/"+name))
target=str(PurePosixPath(base)/"global_step_2")
if target!="/runs/gate-a-opinion-20261127/global_step_2":raise RuntimeError("Unsafe retention path")
v.remove_file(target,recursive=True)
result={"removed_full_state":target,"retained_full_states":[3,8],"retained_exports":[2,3,8],"archived_small_state_files":9,"step8_template_exact":True,"basis":"Existing Gate A latest2 retention; step2 and step8 export passed, sampler2-to8 audit already persisted"}
write_json(ROOT/"artifacts/training-bootstrap/retention_result.json",result)
print(json.dumps(result))
