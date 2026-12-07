"""Identity-correct policy channel, independent of reference/Judge inputs."""
from .identity_mode import canonicalize_target_authors, identity_fingerprint
from .protocol import messages_for, render_prompt, PROTOCOL_HASH
from .io import digest

def protocol_fingerprint():
    # Data required only when preparing real requests, never at module import.
    return digest({"assets":PROTOCOL_HASH,"identity":identity_fingerprint(),"adapter":1})

def policy_messages(sample,task,*,identity_scope,states=None):
    fixed=canonicalize_target_authors(sample,split=identity_scope)
    return messages_for(fixed,task,states=states)

def policy_prompt(sample,task,*,identity_scope,states=None):
    return render_prompt(policy_messages(sample,task,identity_scope=identity_scope,states=states),task)


def judge_prompt(sample,metric,candidate,*,identity_scope):
    from .protocol import judge_prompt as native_prompt
    fixed=canonicalize_target_authors(sample,split=identity_scope)
    # No conditioned bundle parameter: Judge sees original context/reference/candidate.
    return native_prompt(fixed,metric,candidate)
