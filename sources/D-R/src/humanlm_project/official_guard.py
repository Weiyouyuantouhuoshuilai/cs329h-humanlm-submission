"""Fail closed before paid judging unless an independent pinned-upstream audit passed."""
from pathlib import Path
import hashlib
from .io import digest,read_json
def protocol_fingerprint(root):
    root=Path(root)
    paths=[root/"src/humanlm_project"/name for name in ("protocol.py","official_persona.py","inference.py","llm_gateway.py","official_guard.py","evaluate.py","scores.py","io.py")]
    paths += [root/"configs/baseline.json",root/"configs/upstream.lock.json",root/"analysis/audit_pilot.py",root/"infra/modal_app.py"]
    paths += sorted((root/"src/humanlm_project/assets").iterdir())
    upstream=root/"external/humanlm/humanlm_train/verl-recipe-humanlm/humanlm"
    paths += [upstream/name for name in ("process_dataset.py","utils.py","state_dataset.py","humanlm_agent_loop.py",
              "train_rl_humanlm.sh","state_config/sebvgcr.json","metrics/state_reward.py","metrics/state_reward_on_response.py")]
    if any(not p.is_file() for p in paths):
        raise RuntimeError("Pinned protocol sources missing; paid evaluation blocked")
    return digest({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
def require_official_attestation(root):
    path=Path(root)/"data/official_protocol_attestation.json"
    if not path.exists():
        raise RuntimeError("Official full-prompt parity audit missing; run analysis/audit_pilot.py before paid judging")
    data=read_json(path)
    if data.get("passed") is not True or data.get("fingerprint")!=protocol_fingerprint(root):
        raise RuntimeError("Official full-prompt parity audit failed/stale; paid evaluation blocked")
    return data
