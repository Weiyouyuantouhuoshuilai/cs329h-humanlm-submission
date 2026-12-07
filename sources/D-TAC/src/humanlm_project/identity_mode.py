"""Select the existing identity adapter without modifying its implementation."""
import copy
from .identity import canonicalize_target_authors as corrected, identity_fingerprint as corrected_fingerprint
ENABLED = True

def set_identity_fix(enabled):
    global ENABLED
    if type(enabled) is not bool:raise ValueError("identity_fix must be boolean")
    ENABLED=enabled

def canonicalize_target_authors(sample, *, split):
    return corrected(sample,split=split) if ENABLED else copy.deepcopy(sample)

def identity_fingerprint():
    result=corrected_fingerprint()
    return result if ENABLED else {**result,"identity_fix":False}
