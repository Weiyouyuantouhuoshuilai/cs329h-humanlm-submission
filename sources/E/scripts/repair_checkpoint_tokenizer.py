"""Repair path-literal tokenizer metadata; preserve before/after provenance, never weights."""
import io,json,hashlib
from pathlib import Path
import modal,pyarrow.parquet as pq
from transformers import AutoTokenizer
from humanlm_project.credentials import load_project_env
from humanlm_project.io import read_json,write_json,digest
from humanlm_project.protocol import ASSETS,CHAT_TEMPLATE,render_prompt
from humanlm_project.official_persona import format_persona
root=Path(__file__).resolve().parents[1];load_project_env();cfg=read_json(root/"configs/gate_a.json")
v=modal.Volume.from_name("cs329h-humanlm-training",create_if_missing=False,version=2)
base=f"/runs/{cfg['run_id']}";local=root/"artifacts/training-bootstrap/tokenizer_metadata_fix";local.mkdir(parents=True,exist_ok=True)
folder=local/"exported_tokenizer";folder.mkdir(exist_ok=True)
for name in ("tokenizer.json","tokenizer_config.json","chat_template.jinja"):
    (folder/name).write_bytes(b"".join(v.read_file(f"{base}/export_step_2/{name}")))
old=(folder/"chat_template.jinja").read_text()
expected_path="./recipe/humanlm/chat_templates/qwen3_multi_role_template_think.jinja"
if old not in (expected_path,CHAT_TEMPLATE):raise RuntimeError("Unexpected metadata; inspect instead of overwrite")
backup=local/"original_chat_template.jinja"
if not backup.exists():backup.write_text(old)
row=pq.read_table(root/"data/training/opinion-50p/val.parquet").to_pylist()[0]
messages=[dict(x) for x in row["prompt"]];persona=format_persona(json.loads(row["extra_info"]["persona"]))
messages[0]["content"]=(ASSETS/"sebvgcr_response.txt").read_text().strip().format(persona=persona)
bad=AutoTokenizer.from_pretrained(folder,local_files_only=True)
old_ids=bad.apply_chat_template(messages,speak_as="HUMAN",enable_thinking=True,add_generation_prompt=True,tokenize=True)
(folder/"chat_template.jinja").write_text(CHAT_TEMPLATE)
fixed=AutoTokenizer.from_pretrained(folder,local_files_only=True)
rendered=fixed.apply_chat_template(messages,speak_as="HUMAN",enable_thinking=True,add_generation_prompt=True,tokenize=False)
assert rendered==render_prompt(messages,"response"),"Independent prompt renderer mismatch"
ids=fixed(rendered,add_special_tokens=False)["input_ids"]
assert 100<len(ids)<=5120 and ids!=old_ids,"Native prompt was not restored"
report={"run_id":cfg["run_id"],"checkpoint_step":2,"old_template":old,"old_input_tokens":len(old_ids),
        "corrected_input_tokens":len(ids),"expected_token_ids_sha256":digest(ids),"template_sha256":hashlib.sha256(CHAT_TEMPLATE.encode()).hexdigest(),
        "independent_render_parity":True,"weights_modified":False,"supersedes":"export_verification_step_2 before template repair"}
write_json(local/"repair.json",report)
prior=b"".join(v.read_file(f"{base}/export_verification_step_2.json"))
(local/"forward_before_template_fix.json").write_bytes(prior)
with v.batch_upload(force=True) as batch:
    for path in ("global_step_2/actor/huggingface","export_step_2"):
        batch.put_file(io.BytesIO(CHAT_TEMPLATE.encode()),f"{base}/{path}/chat_template.jinja")
    batch.put_file(local/"repair.json",f"{base}/tokenizer_metadata_repair.json")
    batch.put_file(io.BytesIO(prior),f"{base}/export_verification_step_2_pre_template_fix.json")
print({k:report[k] for k in ("old_input_tokens","corrected_input_tokens","independent_render_parity","weights_modified")})
