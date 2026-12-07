"""Paper eval_only uses r.json; Blog training validation uses sebvgcr.json."""
import json,hashlib
from pathlib import Path
from humanlm_project.io import digest,read_json
from humanlm_project.protocol import messages_for,render_prompt,judge_prompt,PROTOCOL_HASH
from humanlm_project.official_persona import format_persona
ROOT=Path(__file__).resolve().parents[1]
RECIPE=ROOT/'external/humanlm/humanlm_train/verl-recipe-humanlm/humanlm'
def evidence():
    config=read_json(RECIPE/'state_config/r.json')
    return {'recipe_commit':'6a7dbd3f143fc0a9af599ed7a458fc503341f846','state_config':'r.json','response_description':config['response']['desc'],'state_config_sha256':hashlib.sha256((RECIPE/'state_config/r.json').read_bytes()).hexdigest(),'base_template_sha256':hashlib.sha256((RECIPE/'system_prompts/base.txt').read_bytes()).hexdigest(),'placeholder_adapter':'Official processor formats state_template, while checked-in base.txt names it hierarchy_template; fill identical tags under both names.'}
def template(recipe=None):
    recipe=Path(recipe) if recipe else RECIPE
    config=read_json(recipe/'state_config/r.json')
    tags='\n'.join(f"<{key}>\n<{value['desc']}>\n</{key}>" for key,value in config.items())
    notes='- Follow the exact order and use the exact XML-style tags\n- Do not output anything outside these XML-style tags'
    return (recipe/'system_prompts/base.txt').read_text().format(state_template=tags,hierarchy_template=tags,additional_notes=notes)
def messages(sample):
    result=messages_for(sample)
    persona=json.loads(sample['persona']) if isinstance(sample['persona'],str) else sample['persona']
    result[0]['content']=template().format(persona=format_persona(persona))
    return result
def align_requests(requests,samples):
    by_id={s['sample_id']:s for s in samples};result=[]
    for original in requests:
        request=dict(original);msgs=messages(by_id[request['sample_id']])
        request['prompt']=render_prompt(msgs,'response');request['messages']=msgs
        request['protocol_hash']=digest({'base_assets':PROTOCOL_HASH,'paper_native':evidence()})
        identity={k:v for k,v in request.items() if k not in ('cache_key','messages')}
        request['cache_key']=digest(identity);result.append(request)
    return result
def scoring_prompt(sample,metric,candidate):
    if metric!='response':return judge_prompt(sample,metric,candidate)
    from humanlm_project.training_reward import group_prompt
    extra={'raw_prompt':json.dumps(messages(sample)),'state_name':'response','state_desc':evidence()['response_description']}
    return group_prompt([candidate],sample['completion'],extra)
def require_alignment():
    alignment=read_json(ROOT/'configs/opinion_joint.paper_alignment.json')
    if alignment.get('status')!='passed_before_test_access' or alignment.get('evidence')!=evidence():raise RuntimeError('Paper native r prompt alignment not verified')
    return alignment
