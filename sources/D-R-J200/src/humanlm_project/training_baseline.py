"""Training baseline choices; no cloud or training side effects."""
WEEKEND = "weekend-v8"
LEGACY = "research-explicit1024-v1"

def runtime_profile(science):
    # Missing field means an archived research configuration, never a silent upgrade.
    value = science.get("runtime_profile", LEGACY)
    if value not in (WEEKEND, LEGACY):
        raise ValueError("Unknown training runtime profile")
    expected = None if value == WEEKEND else 1024
    if science.get("engine_max_tokens") != expected:
        raise ValueError("Engine budget must match the selected runtime profile")
    if type(science.get("identity_fix", True)) is not bool:
        raise ValueError("identity_fix must be an explicit boolean")
    if value == WEEKEND and science.get("penalty") is not None:
        raise ValueError("The weekend baseline has no added length penalty")
    return value
