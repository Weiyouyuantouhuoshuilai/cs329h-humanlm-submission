import pathlib,shutil,json,sys,time,hashlib,subprocess
src=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/workspace/cs329h-research-jcn-20261203');dst=pathlib.Path('/workspace/cs329h-research-closed-dpsync-20261203');ctl=pathlib.Path('/workspace/jcn-closed-control');ctl.mkdir(exist_ok=True)
if dst.exists():raise RuntimeError('Frozen destination already exists; resume its recorded controls instead of rebuilding live code')
if not dst.exists():
 dst.mkdir()
 for name in ['src','configs','infra','evaluation','research','scripts']:
  shutil.copytree(src/name,dst/name,ignore=shutil.ignore_patterns('__pycache__'))
 for name in ['external','.env']:(dst/name).symlink_to(src/name,target_is_directory=name=='external')
 shutil.copytree((src/'runtime').resolve(),dst/'runtime',ignore=shutil.ignore_patterns('__pycache__','.git'),symlinks=True)
 subprocess.run([sys.executable,str(src/'infra/runpod/fsdp_dynamic_batch_dp_sync.py'),str(dst/'runtime')],check=True)
original={'training':{'model':'openai/gpt-5-mini','canonical_model':'openai/gpt-5-mini-2025-08-07','upstream_provider':'OpenAI','reasoning_effort':'medium','max_tokens':4096,'input_usd_per_million':.25,'output_usd_per_million':2,'temperature':1},'evaluation':{'model':'anthropic/claude-haiku-4.5','canonical_model':'anthropic/claude-4.5-haiku-20251001','upstream_provider':'Anthropic','max_tokens':4096,'input_usd_per_million':1,'output_usd_per_million':5,'temperature':0}}
profile={'schema':2,'protocol_id':'humanlm-research-closed-weekend-20261203-v1','scope':['RQ1','RQ2','RQ3'],'rubrics':'pinned_official_unchanged','status':'User directed closed Judge rerun 2026-12-03; original GPT5mini training and Haiku evaluation, no group schema'}
for role,cfg in [(k,original[k]) for k in ['training','evaluation']]:
 profile[role]={**cfg,'transport':'openrouter','allow_fallbacks':False,'fee_buffer':1.06,'timeout_seconds':180,'provider_slug':cfg['upstream_provider'].lower()}
 if role=='training':profile[role]['require_reasoning_evidence']=True
(dst/'configs/training_judges.json').write_text(json.dumps(profile,indent=2))
p=dst/'src/humanlm_project/judge_profile.py';t=p.read_text();anchor="    profiles = {"
closed="""    if cfg.get('protocol_id') == 'humanlm-research-closed-weekend-20261203-v1':
        expected = {'training': ('openai/gpt-5-mini','OpenAI'), 'evaluation': ('anthropic/claude-haiku-4.5','Anthropic')}
        for role,(model,provider) in expected.items():
            v=cfg[role]
            if v['model']!=model or v['upstream_provider']!=provider or v['max_tokens']!=4096 or v.get('group_json_schema'):
                raise ValueError('Original closed Judge settings changed')
        if cfg['training'].get('reasoning_effort')!='medium':raise ValueError('Original GPT5mini medium required')
        return cfg
"""
if closed not in t:
 assert t.count(anchor)==1;p.write_text(t.replace(anchor,closed+anchor,1))
p=dst/'src/humanlm_project/research.py';shutil.copy2(src/'src/humanlm_project/research.py',p);t=p.read_text();a='if config["condition"] in ("C","N") and s.get("horizon")==100: horizon=100';b='if config["condition"] in ("C","N") and s.get("horizon") in (100,150): horizon=s["horizon"]';t=t.replace(a,b) if a in t else t
if b not in t:
 anchor='    if s["initial_model"] != init or s["reference_model"] != init:'
 assert anchor in t;t=t.replace(anchor,'    '+b+'\n'+anchor)
p.write_text(t)
# The user reverted to the original closed Judge; no schema or gpt-oss BYOK hooks.
sys.path.insert(0,str(dst/'src'))
from humanlm_project.io import digest
from humanlm_project.judge_profile import frozen_judges
from humanlm_project.research_runtime import compile_launch,resolve_launch
assert frozen_judges(dst)==profile
for label,oldrid,horizon,gpus in [('J-fix','research-jfix276-cerebras-20261203-r1',276,[0,1,2,3]),('C','rq2-c-ossm-v1',150,[4,5,6,7]),('N','rq2-n-ossm-v1',50,[4,5,6,7])]:
 oldrun=pathlib.Path('/workspace/humanlm-cache/research/runs')/oldrid
 if label=='J-fix':
  template=pathlib.Path('/workspace/jcn-control') if pathlib.Path('/workspace/jcn-control/J-fix.json').exists() else src/'research/closed_jcn_20261203/control'
  cfg=json.loads((template/'J-fix.json').read_text());bind=json.loads((template/'J-fix.bindings.json').read_text())
 else:
  if (oldrun/'active_invocation.json').exists():
   old=json.loads((oldrun/'active_invocation.json').read_text());cfg=old['config'];bind=old['bindings']
  else:
   template=src/'research/closed_jcn_20261203/control';cfg=json.loads((template/(label+'.json')).read_text());bind=json.loads((template/(label+'.bindings.json')).read_text())
 oldscience=json.loads(json.dumps(cfg['science']))
 cfg['run_id']='closed-'+('jfix276' if label=='J-fix' else label.lower()+str(horizon))+'-20261203-v1'
 cfg['science'].update(horizon=horizon,judge_protocol=profile['protocol_id'],judges_sha256=digest(profile));cfg['execution'].update(stop_step=horizon,execute=False)
 cfg['resources']['gpu_ids']=gpus;bind.update(project_root=str(dst),runtime_root=str(dst/'runtime'),checkpoint_keep=1)
 # No validation Judge calls inside training: fixed500 endpoints run separately.
 spec=compile_launch(cfg,bind)
 spec['argv']+=['trainer.test_freq=-1','trainer.val_before_train=False','trainer.total_epochs=2' if horizon==150 else 'trainer.total_epochs=1','trainer.save_freq=25','trainer.max_actor_ckpt_to_keep=1']
 # Retain selected inference-export nodes; all scientific changes are explicit below.
 resolved=resolve_launch(spec)
 (ctl/(label+'.json')).write_text(json.dumps(cfg,indent=2));(ctl/(label+'.bindings.json')).write_text(json.dumps(bind,indent=2));(ctl/(label+'.launch.json')).write_text(json.dumps(spec,indent=2));(ctl/(label+'.resolved.json')).write_text(json.dumps(resolved,indent=2))
 changes={k:{'before':oldscience.get(k),'after':v} for k,v in cfg['science'].items() if oldscience.get(k)!=v}
 print('PREPARED',label,cfg['run_id'],'SCIENCE_DIFF',json.dumps(changes))
print('GPU_PROCESSES',subprocess.getoutput('nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader'))
print('LOCAL_CODE_ROOT',str(dst))
