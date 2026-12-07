"""Approved additive state-use instructions; official train/eval bodies stay separate."""
import hashlib,json
from pathlib import Path
from .protocol import STATES
PROMPT_PATH=Path(__file__).parent/'prompt_templates/predicted_states_v1.txt'
PROTOCOL_ID='humanlm-explicit-state-guidance-v1'

def identity():
    return {'version':PROTOCOL_ID,'instructions_sha256':hashlib.sha256(PROMPT_PATH.read_bytes()).hexdigest(),
        'placement':'append_to_original_system_prompt','serialization':'json.ensure_ascii_false.sort_keys_true',
        'fields':sorted(STATES),'approval_date':'2026-12-02'}

def append(system,bundle):
    if set(bundle)!=set(STATES) or any(not isinstance(v,str) or not v.strip() for v in bundle.values()):
        raise ValueError('Expected all six nonempty predicted state texts')
    return system+'\n\n'+PROMPT_PATH.read_text().rstrip()+'\n\n'+json.dumps(bundle,ensure_ascii=False,sort_keys=True)
