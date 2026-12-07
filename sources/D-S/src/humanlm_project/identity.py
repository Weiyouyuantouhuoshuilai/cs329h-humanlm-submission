"""Explicit target identity adaptation for the pinned public dataset.

Identity tables are Pod-only data, never model labels or generated guesses.
"""
import copy
import hashlib
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/identity/manifest.json"

class IdentityResolutionError(ValueError):
    pass

@lru_cache(maxsize=2)
def _mapping(split):
    if split not in ("train", "evaluation"):
        raise IdentityResolutionError(f"Unsupported identity scope: {split}")
    manifest = json.loads(MANIFEST.read_text())
    if manifest.get("schema") != 1:
        raise IdentityResolutionError("Unsupported identity manifest")
    entry = manifest["maps"][split]
    path = MANIFEST.parent / entry["file"]
    if path.resolve().parent != MANIFEST.parent.resolve():
        raise IdentityResolutionError("Identity map must be inside its manifest directory")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise IdentityResolutionError("Identity map hash mismatch")
    mapping = json.loads(raw)
    if len(mapping) != entry["users"] or len(set(mapping.values())) != len(mapping):
        raise IdentityResolutionError("Identity map is not one-to-one")
    if any(not isinstance(k, str) or not k or not isinstance(v, str) or not v for k, v in mapping.items()):
        raise IdentityResolutionError("Identity map contains an invalid identifier")
    return mapping

def identity_fingerprint():
    return {
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }

def canonicalize_target_authors(sample, *, split):
    """Copy only context metadata, standardizing the target author's identifier.

    Anonymous IDs, raw row hashes, text, persona and references are preserved.
    Unknown identities fail rather than silently leaving the target unrecognized.
    """
    uid = sample["user_id"]
    alias = _mapping(split).get(uid)
    if alias is None:
        raise IdentityResolutionError("No verified target identity in the requested scope")
    result = dict(sample)
    context = sample["prompt"]
    context = json.loads(context) if isinstance(context, str) else copy.deepcopy(context)
    for message in context:
        metadata = message["metadata"]
        metadata = json.loads(metadata) if isinstance(metadata, str) else metadata
        if metadata.get("author") == alias:
            metadata["author"] = uid
        message["metadata"] = metadata
    result["prompt"] = context
    return result


def configure_manifest(path):
    """Explicit Pod data binding, never automatic credential/cache discovery."""
    global MANIFEST
    MANIFEST=Path(path).resolve()
    _mapping.cache_clear()
