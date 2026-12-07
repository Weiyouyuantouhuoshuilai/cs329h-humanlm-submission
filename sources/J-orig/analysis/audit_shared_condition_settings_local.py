from pathlib import Path
import json,hashlib
r=Path('/home/ruich/workspace/repos/cs329h-research')
roots={'main':r,'E':r.parent/'cs329h-research-rq3'}
paths={'C_actual':(r,'research/closed_jcn_20261203/control/C.json'),'N_actual':(r,'research/closed_jcn_20261203/control/N.json'),'C_template':(r,'research/configs/C.json'),'N_template':(r,'research/configs/N.json'),'D_predictor':(r,'research/experiments/rq2/d/predictor.json'),'D_response':(r,'research/experiments/rq2/d/response.pending.json')}
for name in ['E1','E2','E-R-H','E-R-Q']:
 paths[name]=(roots['E'],'research/experiments/rq3/configs/'+name+'.json')
out={}
for name,(root,rel) in paths.items():
 p=root/rel;d=json.loads(p.read_text());s=d['science']
 out[name]={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'run_id':d['run_id'],'tasks':s['active_tasks'],'conditioning':s['conditioning'],'initial_model':s['initial_model'],'reference_model':s['reference_model'],'horizon':s['horizon'],'stop':d['execution']['stop_step'],'gpus':d['resources']['gpu_ids'],'penalty':s['penalty'],'judge_protocol':s['judge_protocol'],'judge_hash':s['judges_sha256']}
shared={}
for name,root in roots.items():
 a=(root/'src/humanlm_project/research_runtime.py').read_text()
 t=(root/'src/humanlm_project/training_runtime.py').read_text()
 shared[name]={'engine_budget_patch_present':'patch_sampling_budget(agent.read_text())' in a,'penalty_hook_installed':'patch_penalty_hook(reward.read_text())' in a,'outer_retry_changed_to1':"num_retries: int = 1" in t,'dp_sync_patch_in_shared_builder':'dp_group=torch.distributed.group.WORLD' in a+t,'adapter_sha256':hashlib.sha256((root/'src/humanlm_project/research_adapters.py').read_bytes()).hexdigest()}
dest=r/'research/audits/20261203-jfix-vs-weekend/shared_conditions_inventory.json'
dest.write_text(json.dumps({'scope':'static local config/code inventory; no claim of actual future runtime','conditions':out,'shared_builders':shared,'network_calls':0,'training_configs_modified':False},ensure_ascii=False,indent=2))
print('SHARED',json.dumps(shared));print('INVENTORY',str(dest))
