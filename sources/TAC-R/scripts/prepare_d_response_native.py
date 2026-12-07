#!/usr/bin/env python3
"""Prepare the user-selected D200 predictor -> Q/J0 responder stage, without paid calls."""
import argparse,json,sys,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.io import read_json,write_json,digest,read_jsonl
from humanlm_project.rq2_d import configuration,select_response,validate
from humanlm_project.research_runtime import compile_launch
from humanlm_project.research_data import build_state_cache
from humanlm_project.research_evaluation import request_protocol_identity,requests_for
from humanlm_project.identity_mode import set_identity_fix
from humanlm_project.identity import configure_manifest
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--source-control',default='/workspace/d-state-native-control-20261204')
p.add_argument('--output',required=True,type=Path)
p.add_argument('--storage-root',default='/workspace/humanlm-cache/research/d-response-native-20261204')
p.add_argument('--runtime-root',default='/workspace/cs329h-weekend/runtime')
p.add_argument('--run-id',default='d-response-q-p200-native-20261204-v1')
p.add_argument('--predictor-run',type=Path,default=Path('/workspace/humanlm-cache/research/d-native-20261204/runs/d-state-q-native-20261204-v1'))
p.add_argument('--predictor-evaluation',type=Path,default=Path('/workspace/humanlm-cache/research/d-native-20261204/evaluations/Dstate200'))
a=p.parse_args()
if a.output.exists():p.error('Use a fresh preparation bundle')
ctl=Path(a.source_control);old=read_json(ctl/'assets.json')
receipt_file=a.predictor_run/'export_verification_step_200.json'
receipt=read_json(receipt_file)
if receipt.get('status')!='passed' or receipt['model'].get('step')!=200:raise ValueError('Verified D200 predictor required')
predictor={k:v for k,v in receipt['model'].items() if k!='path'}
cfg=select_response(configuration('response',a.run_id),'Q',276,optimizer_policy='fresh',reference_policy='same-initialization')
cfg['execution']['stop_step']=200
cfg['resources'].update(gpu_ids=list(range(8)),storage_root=a.storage_root)
cfg['science']['identity_fix']=False
validate(cfg)
root=Path(a.storage_root);root.mkdir(parents=True,exist_ok=True)
set_identity_fix(False);configure_manifest(old['identity_manifest'])
source=a.predictor_evaluation
samples=read_json(source/'samples.json');manifest=read_json(source/'manifest.json')
protocol={'prompt_sha256':request_protocol_identity(manifest['protocol']),'decoding':manifest['decoding'],'parser':manifest['protocol']['native_parser_sha256']}
cache,coverage=build_state_cache(samples,read_jsonl(source/'generation_requests.jsonl'),read_jsonl(source/'generations.jsonl'),split='validation',predictor=predictor,expected_protocol=protocol,manifest=manifest)
if coverage['missing_ids']:raise ValueError('Predictor validation outputs need repair: '+str(len(coverage['missing_ids'])))
(root/'caches').mkdir(exist_ok=True)
val_cache=root/'caches/d200-validation.json'
if val_cache.exists() and read_json(val_cache)!=cache:raise ValueError('Frozen validation cache differs')
write_json(val_cache,cache);write_json(val_cache.with_suffix('.coverage.json'),coverage)
expected_val={'predictor':predictor,**protocol}
base_model=read_json(Path(old['base_eval'])/'manifest.json')['model']
_,val_requests=requests_for(samples,base_model,split='validation',recipe=ROOT/'external/humanlm/humanlm',tasks=['response'],cache_records=cache,expected_cache=expected_val)
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(old['Q_model_path'],local_files_only=True,trust_remote_code=False)
lens=[len(x) for x in tok([q['prompt'] for q in val_requests],add_special_tokens=False)['input_ids']]
eligibility={'total':len(samples),'eligible':sum(n<=5120 for n in lens),'max_prompt_tokens':max(lens),'overlong_sample_ids':[q['sample_id'] for q,n in zip(val_requests,lens) if n>5120],'samples_sha256':digest(samples)}
binding=read_json(ctl/'D-state.bindings.json')
data=str(root/'data'/a.run_id);frozen=str(root/'frozen'/a.run_id)
binding.update(project_root=str(ROOT),runtime_root=a.runtime_root,model_path=old['Q_model_path'],train_file=data+'/train.parquet',val_file=data+'/validation500.parquet',validation_size=500,ray_cpus=32,checkpoint_frequency=25,checkpoint_keep=2)
binding['ray_ports']={k:v+400 for k,v in binding['ray_ports'].items()}
spec=compile_launch(cfg,binding)
assets={**old,'project_root':str(ROOT),'runtime_root':a.runtime_root,'storage_root':str(root),'predictor_receipt':str(receipt_file),'predictor':receipt['model'],'validation_cache_file':str(val_cache),'expected_validation_cache':expected_val,'response_initialization':'Q/J0','response_reference':'Q/J0','initial_model_receipt':old['Q_model_receipt'],'run_id':a.run_id}
n=len(read_json(old['train_samples']))
proposal={'approved':False,'scope':'D frozen predictor200 -> Q/J0 response learner200, same J validation500 and checkpoints','training_api_usd':25,'endpoint_api_usd':145,'modal_compute_usd':32,'storage_transfer_usd':15,'estimated_total_usd':217,'requested_cap_usd':250,'requested_hours':10,'pod_rent_included':False,'cache':'8 existing Pod GPUs, complete unchanged training pool, no Judge calls','training_pool_rows':n,'train_state_predictions':n*6,'validation_state_predictions_reused':3000,'new_validation_predictor_calls':0,'response_evaluation':'conditioned R/S plus learner direct D','evaluation_steps':[0,25,75,125,175,200],'baseline_direct_D':'reuse J0 only after exact request/source identity check; conditioned R/S0 must be newly evaluated'}
a.output.mkdir(parents=True)
for name,value in [('config.json',cfg),('bindings.json',binding),('assets.json',assets),('launch.template.json',spec),('validation-eligibility.json',eligibility),('budget-proposal.json',proposal),('evaluation-plan.json',{'steps':[0,25,75,125,175,200],'panel_size':500,'response_tasks':['response'],'direct_tasks':cfg['science']['active_tasks'] if False else ['stance','emotion','belief','value','goal','communication'],'conditioning':'D200 states for response only','learner_initialization':'J0','response_thinking':True,'state_thinking':False,'paid_execution_approved':False})]:
 write_json(a.output/name,value)
print(json.dumps({'bundle':str(a.output),'initialization':'Q/J0','predictor_step':200,'horizon':276,'stop_step':200,'training_pool_rows':n,'train_state_predictions':n*6,'validation_cache_reused':coverage['complete'],'validation_eligibility':eligibility,'requested_budget_usd':250,'requested_hours':10,'new_paid_calls':0}))
