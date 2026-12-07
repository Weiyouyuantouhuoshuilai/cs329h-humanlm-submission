"""Install TAC hooks only in an isolated copy of the J-orig weekend runtime."""
import hashlib
from pathlib import Path

from humanlm_project.io import read_json, write_json
from humanlm_project.research_runtime import build
from humanlm_project.rq4.tac.config import UPSTREAM

TRAINER = "verl/trainer/ppo/ray_trainer.py"
ACTOR = "verl/workers/actor/dp_actor.py"


def replace_hook(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise ValueError(f"Unexpected J-orig runtime hook location: {anchor.strip()}")
    return source.replace(anchor, replacement, 1)


def patch_trainer(source):
    anchor = '                    batch: DataProto = DataProto.from_single_dict(batch_dict)\n'
    source = replace_hook(source, anchor, anchor +
        "                    tac_active = bool(self.config.data.get('research', {}).get('tac_manifest'))\n"
        "                    if tac_active:\n"
        "                        self.train_dataloader.sampler.verify_batch(batch, self.global_steps)\n")
    anchor = "                                actor_output = self._update_actor(batch)\n"
    source = replace_hook(source, anchor,
        "                                if tac_active:\n"
        "                                    self.train_dataloader.sampler.verify_batch(batch, self.global_steps, rollouts=True)\n"
        "                                    batch.meta_info['tac_projection'] = True\n" + anchor)
    anchor = "                            check_actor_health(actor_output.meta_info['metrics'])\n"
    return replace_hook(source, anchor,
        "                            if tac_active:\n"
        "                                from humanlm_project.rq4.tac.driver import take_projection\n"
        "                                sketch = take_projection(actor_output.meta_info['metrics'])\n" + anchor +
        "                            if tac_active:\n"
        "                                self.train_dataloader.sampler.commit_batch(\n"
        "                                    batch, self.global_steps, sketch, metrics, self.config.trainer.default_local_dir)\n")


def patch_actor(source):
    anchor = "        for _ in range(self.config.ppo_epochs):\n"
    source = replace_hook(source, anchor, "        for ppo_epoch in range(self.config.ppo_epochs):\n")
    anchor = "                grad_norm = self._optimizer_step()\n"
    return replace_hook(source, anchor,
        "                if (data.meta_info.get('tac_projection')\n"
        "                        and ppo_epoch + 1 == self.config.ppo_epochs\n"
        "                        and batch_idx + 1 == len(mini_batches)):\n"
        "                    from humanlm_project.rq4.tac.projection import actor_projection\n"
        "                    actor_projection(self, metrics)\n" + anchor)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_runtime(destination, *, verl_source, recipe_checkout):
    root = build(destination, verl_source=verl_source, recipe_checkout=recipe_checkout)
    receipt_path = root / "project_overlay.json"
    receipt = read_json(receipt_path)
    for relative, patch in ((TRAINER, patch_trainer), (ACTOR, patch_actor)):
        target = root / relative
        patched = patch(target.read_text())
        compile(patched, str(target), "exec")
        target.write_text(patched)
        receipt["patched_sha256"][relative] = file_hash(target)
    receipt["tac_upstream"] = UPSTREAM
    write_json(receipt_path, receipt)
    return root


def verify_runtime(root):
    root = Path(root)
    receipt = read_json(root / "project_overlay.json")
    if receipt.get("tac_upstream") != UPSTREAM or any(
        receipt["patched_sha256"].get(relative) != file_hash(root / relative)
        for relative in (ACTOR, TRAINER)
    ):
        raise ValueError("Build the isolated TAC runtime before preparing the run")
