"""Changes applied only to the isolated D-PAC runtime copy."""
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

from humanlm_project.io import read_json, write_json
from humanlm_project.research_runtime import build


def patch(source):
    import re
    hooks = (
        ("batch: DataProto = DataProto.from_single_dict(batch_dict)",
         ("if self.config.data.get('research', {}).get('pac_bundle'):",
          "    self.train_dataloader.sampler.verify_step(self.global_steps)")),
        ("check_actor_health(actor_output.meta_info['metrics'])",
         ("if self.config.data.get('research', {}).get('pac_bundle'):",
          "    self.train_dataloader.sampler.commit_batch(",
          "        batch, self.global_steps, metrics, self.config.trainer.default_local_dir)")),
        ("self._save_checkpoint()",
         ("if self.config.data.get('research', {}).get('pac_bundle'):",
          "    from humanlm_project.rq4.runtime import preserve_checkpoint",
          "    preserve_checkpoint(self.config.trainer.default_local_dir, self.global_steps)")),
    )
    for anchor, lines in hooks:
        matches = list(re.finditer(r"(?m)^([ \t]*)" + re.escape(anchor) + r"\n", source))
        if len(matches) != 1:
            raise ValueError(f"Unexpected VERL hook anchor: {anchor}")
        match = matches[0]
        insert = "".join(match.group(1) + line + "\n" for line in lines)
        source = source[:match.end()] + insert + source[match.end():]
    compile(source, "<dpac-trainer>", "exec")
    return source


def build_runtime(destination, *, verl_source, recipe_checkout):
    root = build(destination, verl_source=verl_source, recipe_checkout=recipe_checkout)
    relative = "verl/trainer/ppo/ray_trainer.py"
    trainer = root / relative
    trainer.write_text(patch(trainer.read_text()))
    receipt_path = root / "project_overlay.json"
    receipt = read_json(receipt_path)
    receipt["dpac"] = "1.1"
    receipt["patched_sha256"][relative] = hashlib.sha256(trainer.read_bytes()).hexdigest()
    write_json(receipt_path, receipt)
    return root


def preserve_checkpoint(run_dir, step):
    from humanlm_project.rq4.pac import EVAL_STEPS

    if step != 50 and step not in EVAL_STEPS[1:]:
        return
    run = Path(run_dir)
    if (run / "latest_checkpointed_iteration.txt").read_text().strip() != str(step):
        raise RuntimeError("Native checkpoint has not committed")
    source = run / f"global_step_{step}"
    parent = run / ("preserved" if step == 50 else ".evaluation_sources")
    parent.mkdir(exist_ok=True)
    target = parent / source.name
    if target.exists():
        # Never silently replace a previously evaluated checkpoint with another branch.
        if (target / "data.pt").stat().st_ino != (source / "data.pt").stat().st_ino:
            raise RuntimeError("New checkpoint conflicts with a preserved checkpoint")
        return
    with tempfile.TemporaryDirectory(dir=parent) as staging:
        staged = Path(staging) / source.name
        shutil.copytree(source, staged, copy_function=os.link)
        staged.rename(target)
