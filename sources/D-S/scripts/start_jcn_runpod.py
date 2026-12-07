import os,sys,json,time,copy,subprocess,shutil,hashlib
from pathlib import Path
R=Path('/workspace/cs329h-research-jcn-20261203');CTL=Path('/workspace/jcn-control');CTL.mkdir(exist_ok=True)
sys.path[:0]=[str(R/'src'),str(R/'runtime'),str(R/'runtime/recipe'),str(R/'evaluation')]
from humanlm_project.credentials import load_project_env
load_project_env(R);os.environ.update(HUMANLM_COMPUTE_BACKEND='runpod',PYTHONPATH=':'.join(sys.path[:4]),PATH=str(Path(sys.executable).parent)+':'+os.environ['PATH'])
from humanlm_project.io import read_json,write_json,digest
old=read_json(R/'configs/training_judges.json');cerebras=read_json('/workspace/cs329h-research-p0-cerebras-json/configs/training_judges.json')
profile={**old,'protocol_id':'humanlm-research-gptoss120-cerebras-train-crusoe-eval-v2','status':'Direct user execution instruction 20261203; P0 closed; training provider retained from successful P0, archived A/B evaluation payload unchanged','training':cerebras['training'],'evaluation':old['evaluation']}
write_json(R/'configs/training_judges.json',profile)
from humanlm_project.judge_profile import profile_identity,frozen_judges
frozen_judges(R)
from humanlm_project.identity import configure_manifest,identity_fingerprint
identity='/workspace/research-recovered/data/identity/manifest.json';configure_manifest(identity)
root=Path('/workspace/humanlm-cache/research');src=root/'data/p0-com60';dst=root/'data/jfix-20261203';dst.mkdir(exist_ok=False)
tm=read_json(src/'manifest.json')
for name in ['train.parquet','validation100.parquet']:os.link(src/name,dst/name)
from humanlm_project.research import preset
c=preset('J-fix','research-jfix276-cerebras-20261203');c['execution']['stop_step']=276
c['science']['identity_manifest_sha256']=identity_fingerprint()['manifest_sha256']
tm['active_tasks']=c['science']['active_tasks'];tm['reused_mapped_rows_from']=str(src);write_json(dst/'manifest.json',tm)
c['science']['training_manifest_sha256']=digest(tm)
b=read_json(R/'research/bindings/slot-a.example.json');b.update(project_root=str(R),runtime_root=str(R/'runtime'),train_file=str(dst/'train.parquet'),val_file=str(dst/'validation100.parquet'),checkpoint_frequency=25,checkpoint_keep=1)
write_json(CTL/'J-fix.json',c);write_json(CTL/'J-fix.bindings.json',b)
from humanlm_project.research_runtime import compile_launch
spec=compile_launch(c,b);assert not spec['missing_assets'],spec['missing_assets']
now=time.time();sid='JCN-20261203';auth={'schema':1,'scope':'humanlm-research-stage','approved':True,'stage_id':sid,'total_cap_usd':250,'deadline_unix':now+8*3600,'max_api_requests':100000,'evaluation_rpm':120,'api_min_interval_seconds':0,'lease_rate_usd_per_hour':17.66,'lease_started_unix':now,'lease_ceiling_usd':141.28,'lease_id':sid,'storage_ceiling_usd':5,'ledger_path':str(root/'shared'/f'{sid}_total_budget.json'),'rate_state_path':str(root/'shared/api_rate_state.json'),'modal_volume_name':'cs329h-humanlm-training','actions':{},'training_stop_ceiling_by_run':{c['run_id']:276},'export_steps_by_run':{c['run_id']:[25,75,125,175,225,276]},'user_instruction':'Sync to the pod and launch J-fix, C and N. Restore W&B and monitor the 500-example validation panel.','ceiling_note':'Agent operational safeguard for newly instructed stage, not a claim the user quoted US$250; previous P0 ledger and overrun remain unchanged','previous_P0_cost_snapshot':read_json('/workspace/p0-control/final-cost.json')}
for kind in ['preflight','train','export']:auth['actions'][kind+'/'+c['run_id']]=spec['authorization_identity']
write_json(CTL/'stage.json',auth)
print('JFIX_CPU_ASSET_BINDING',json.dumps({'rows':len(tm['ids']),'tasks':tm['active_tasks'],'horizon':276,'judge_training':'Cerebras FP16 medium strict JSON','judge_eval':'Archived A/B Crusoe BF16 medium unchanged','initial_model':c['science']['initial_model'],'stop':276}),flush=True)
from humanlm_project.research_preflight import preflight
out=root/'runs'/c['run_id'];out.mkdir(exist_ok=False)
preflight(c,b,auth,model_receipt=read_json('/workspace/humanlm-cache/models/Qwen3-8B.export_receipt.json'),identity_manifest=identity,training_manifest=dst/'manifest.json',judge_probe_receipt=None,output=out/'preflight.json',checks_during_training=True)
print('JFIX_ASSETS_AND_ACTUAL_CONFIG_PASSED',flush=True)
job={'project_root':str(R),'config_file':str(CTL/'J-fix.json'),'bindings_file':str(CTL/'J-fix.bindings.json'),'asset_receipt':str(out/'preflight.json')};write_json(CTL/'train-jfix.json',job)
f=(CTL/'jfix-launcher.log').open('a');p=subprocess.Popen([sys.executable,'-m','humanlm_project.research_jobs','train','--job',str(CTL/'train-jfix.json'),'--execute','--authorization',str(CTL/'stage.json')],cwd=R,env=os.environ,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
write_json(CTL/'processes.json',{'J-fix':{'pid':p.pid,'run_id':c['run_id'],'submitted_unix':time.time()},'project':str(R)})
print('JFIX_REAL_TRAINER_LAUNCHED',p.pid,flush=True)
