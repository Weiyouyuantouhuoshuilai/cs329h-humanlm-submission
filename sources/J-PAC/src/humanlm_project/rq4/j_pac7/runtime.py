"""Install the PAC hooks only in a newly built J-PAC-7 runtime."""
import hashlib
from pathlib import Path

from humanlm_project.io import read_json, write_json
from humanlm_project.research_runtime import build
from humanlm_project.rq4.runtime import patch as patch_pac_trainer

RUN_ID = "rq4-j-pac7-q-native-v1"
ROOT = "/workspace/humanlm-cache/research/rq4-j-pac7-v1"
TAG = "j-pac7-v1"


def build_runtime(destination, *, verl_source, recipe_checkout):
    root = build(destination, verl_source=verl_source, recipe_checkout=recipe_checkout)
    trainer = root / "verl/trainer/ppo/ray_trainer.py"
    trainer.write_text(patch_pac_trainer(trainer.read_text()))
    shell = root / "recipe/humanlm/train_rl_humanlm.sh"
    source = shell.read_text()
    anchor = "\nshift 5\n"
    if source.count(anchor) != 1:
        raise ValueError("Unexpected native shell argument handling")
    insert = """\nif [[ "${HUMANLM_RUN_ID:-}" == "rq4-j-pac7-q-native-v1" ]]; then
    set -- "$@" "data.dataloader_num_workers=0" \\
        "data.sampler.class_path=${PYTHONPATH%%:*}/humanlm_project/rq4/j_pac7/driver.py" \\
        "data.sampler.class_name=JointPACSampler" \\
        "++data.research.pac_bundle=${HUMANLM_RUN_DIR}/j_pac7_sampler.json"
fi\n"""
    shell.write_text(source.replace(anchor, anchor + insert, 1))
    receipt_path = root / "project_overlay.json"
    receipt = read_json(receipt_path)
    receipt["j_pac7"] = TAG
    for path in (trainer, shell):
        receipt["patched_sha256"][str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(receipt_path, receipt)
    return root


def verify_runtime(root):
    root = Path(root)
    receipt = read_json(root / "project_overlay.json")
    if receipt.get("j_pac7") != TAG:
        raise ValueError("Use a dedicated J-PAC-7 runtime built by this module")
    for path, expected in receipt["patched_sha256"].items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Runtime hash mismatch at {path}")
