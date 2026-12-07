from pathlib import Path
from humanlm_project.io import read_json,write_json
from humanlm_project.rq3.config import make_config, validate
from humanlm_project.research_handoffs import select_pool
b=Path('/workspace/humanlm-cache/research/e-core200-v3')
r=b/'responder-preparation'
a=read_json(b/'bundle/plan.json')['assets']
p=r/'train-pool4096'
if not p.exists():
  result=select_pool({'project_root':a['project_root'],'recipe':a['training_recipe'],
                      'samples_file':a['train_samples'],'source_manifest_file':a['train_source_manifest'],
                      'rows':4096,'output':str(p)})
  print('POOL_FROZEN', {k:v for k,v in result.items() if k!='sample_ids'},flush=True)
cfg=make_config('E-R','rq3-responder-q0-core-v3',gpu_ids=list(range(8)),horizon=100,stop_step=100)
cfg['resources']['storage_root']=str(b)
write_json(r/'config-proposed.json',cfg)
write_json(r/'stage-plan.json',{'initialization':cfg['science']['initial_model'],
 'training_steps':100,'checkpoint_steps':[0,25,50,75,100],
 'eval_mode':'state-conditioned R and six-dimensional S on a common eligible subset of the fixed 500',
 'expert_nodes':{'E1':200,'E2':200},'prediction_routes':{'E1':['stance','value','goal'],'E2':['emotion','belief','communication']},
 'train_pool_rows':4096,'train_pool':str(p),'nominal_cache_generations':24576,
 'paid_calls_this_preparation':0,'validated':validate(cfg)})
print('RESPONDER_CONFIG_PREPARED',flush=True)
