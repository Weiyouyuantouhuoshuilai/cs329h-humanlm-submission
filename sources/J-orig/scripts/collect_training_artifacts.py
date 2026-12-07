"""Read only: collect small private run logs, never model/optimizer shards."""
from pathlib import Path
import argparse
import modal
from humanlm_project.credentials import load_project_env
from humanlm_project.io import read_json,write_json
root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument("--step",type=int,default=2);parser.add_argument("--config",default="configs/gate_a.json");args=parser.parse_args();step=args.step
load_project_env()
cfg=read_json(root/args.config)
volume=modal.Volume.from_name("cs329h-humanlm-training",create_if_missing=False,version=2)
base=f"/runs/{cfg['run_id']}";target=root/cfg.get("preflight_dir","artifacts/training-bootstrap")/"collected";target.mkdir(parents=True,exist_ok=True)
files=["retention_snapshot.json","retention_events.jsonl","execution_1.json","execution_2.json","gpu_samples.csv","config.json","invocations.json","api_budget.json","train_metrics.jsonl","task_metrics.jsonl","judge_metrics.jsonl","judge_attempts.jsonl","group_metrics.jsonl","console.log","latest_checkpointed_iteration.txt","cpu_export_invocations.json",f"checkpoint_audit_step_{step}.json",f"export_step_{step}.log",f"export_verification_step_{step}.json",f"export_weight_deltas_step_{step}.json","cpu_verify_invocations.json","no_repeat_runtime.jsonl","validation_state_scores.jsonl","native_gpu_forward_step_2.json","resolved_continuation.json","execution_3.json","execution_4.json",f"validation/{step}.jsonl","tokenizer_metadata_repair.json",f"export_verification_step_{step}_pre_template_fix.json"]
files.extend(f"validation/{n}.jsonl" for n in cfg.get("comparison_steps",[]) if n<=step and n!=step)
result={}
for name in dict.fromkeys(files):
    try:
        content=b"".join(volume.read_file(f"{base}/{name}"));destination=target/name;destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(content);result[name]={"bytes":len(content)}
    except (modal.exception.NotFoundError,FileNotFoundError):result[name]={"missing":True}
write_json(target/"collection_manifest.json",result)
print({"downloaded":sum("bytes" in x for x in result.values()),"missing":[k for k,v in result.items() if "missing" in v]})
