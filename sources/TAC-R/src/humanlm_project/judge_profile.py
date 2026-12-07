"""One frozen research Judge for RQ1/2/3; archived experiments remain distinct."""
from pathlib import Path
from .io import digest, read_json
ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = 'humanlm-research-gptoss120-medium-v1'

def frozen_judges(project=None):
    cfg = read_json(Path(project or ROOT) / 'configs/training_judges.json')
    if cfg.get('protocol_id') == 'humanlm-research-closed-weekend-20261203-v1':
        expected = {'training': ('openai/gpt-5-mini','OpenAI'), 'evaluation': ('anthropic/claude-haiku-4.5','Anthropic')}
        for role,(model,provider) in expected.items():
            v=cfg[role]
            if v['model']!=model or v['upstream_provider']!=provider or v['max_tokens']!=4096 or v.get('group_json_schema'):
                raise ValueError('Original closed Judge settings changed')
        if cfg['training'].get('reasoning_effort')!='medium':raise ValueError('Original GPT5mini medium required')
        return cfg
    profiles = {
        PROTOCOL: ('Crusoe', 'crusoe', ['RQ1','RQ2','RQ3'], 'bf16'),
        'humanlm-research-gptoss120-cerebras-train-crusoe-eval-v2': ('Cerebras', 'cerebras', ['RQ1','RQ2','RQ3'], 'fp16'),
        'humanlm-p0-gptoss120-medium-deepinfra-bf16-v1': ('DeepInfra', 'deepinfra', ['P0'], 'bf16'),
        'humanlm-p0-gptoss120-medium-cerebras-fp16-v1': ('Cerebras', 'cerebras', ['P0'], 'fp16'),
        'humanlm-p0-gptoss120-medium-cerebras-fp16-json-v2': ('Cerebras', 'cerebras', ['P0'], 'fp16'),
    }
    if cfg.get('protocol_id') not in profiles:
        raise ValueError('Wrong frozen research Judge protocol')
    provider, slug, scope, precision = profiles[cfg['protocol_id']]
    expected = {'model':'openai/gpt-oss-120b', 'canonical_model':'openai/gpt-oss-120b',
                'transport':'openrouter', 'upstream_provider':provider, 'provider_slug':slug,
                'quantization':precision, 'reasoning_effort':'medium', 'temperature':0,
                'max_tokens':16384, 'allow_fallbacks':False, 'require_reasoning_evidence':True}
    if cfg.get('scope') != scope:
        raise ValueError('Wrong frozen research Judge protocol/scope')
    mixed = cfg['protocol_id'] == 'humanlm-research-gptoss120-cerebras-train-crusoe-eval-v2'
    if not mixed and cfg['training'] != cfg['evaluation']:
        raise ValueError('Research training/evaluation Judge must match')
    for role in ('training','evaluation'):
        role_expected = {**expected, **({'upstream_provider':'Crusoe','provider_slug':'crusoe','quantization':'bf16'} if mixed and role=='evaluation' else {})}
        if any(cfg[role].get(k) != v for k,v in role_expected.items()):
            raise ValueError('Frozen model/provider/reasoning settings changed')
    return cfg

def profile_identity(project=None):
    return digest(frozen_judges(project))

def require_frozen_role(cfg, project=None):
    profile=frozen_judges(project)
    if cfg not in (profile['training'],profile['evaluation']):
        raise ValueError('Scoring configuration differs from frozen research Judge')
    return cfg

def reasoning_evidence(data):
    details = data.get('usage',{}).get('completion_tokens_details') or {}
    count = details.get('reasoning_tokens')
    message = data.get('choices',[{}])[0].get('message',{})
    trace = bool(message.get('reasoning') or message.get('reasoning_content') or message.get('reasoning_details'))
    return {'reported_reasoning_tokens':count, 'has_reasoning_trace':trace,
            'verified': bool((isinstance(count,(int,float)) and count>0) or trace)}
