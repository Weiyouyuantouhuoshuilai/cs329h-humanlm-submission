"""Bind the prepared single-J bundle to restored Pod assets; no Pod configuration changes."""
import argparse,json,os,subprocess,sys
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',required=True);p.add_argument('--control',required=True);p.add_argument('--execute',action='store_true')
 a=p.parse_args();root=Path(a.project).resolve();ctl=Path(a.control).resolve()
 if not a.execute:print('Requires --execute and the existing approved stage.json on Pod');return
 if any(not x.is_relative_to('/workspace') for x in (root,ctl)):raise ValueError('Pod-only preparation')
 os.environ['HUMANLM_COMPUTE_BACKEND']='runpod';sys.path[:0]=[str(root/'src'),str(root/'runtime'),str(root/'runtime/recipe'),str(root/'evaluation')]
 from humanlm_project.io import read_json,write_json,digest
 from humanlm_project.research import STATES
 from humanlm_project.research_jobs import prepare_training
 from humanlm_project.research_handoffs import freeze_training
 from humanlm_project.research_runtime import compile_launch,resolve_launch
 from humanlm_project.research_preflight import preflight
 stage=read_json(ctl/'stage.json')
 if stage.get('approved') is not True or stage.get('total_cap_usd')!=200 or not stage.get('pod_lease_excluded_from_cap'):raise ValueError('Use this single-J approved stage')
 inputs=Path('/workspace/humanlm-cache/research/weekend/inputs')
 val=read_json('/workspace/research-recovered/reference_original/data/validation_panel_500.json')
 if len(val)!=500 or len({x['sample_id'] for x in val})!=500:raise ValueError('Historical fixed500 required')
 write_json(inputs/'validation500/samples.json',val)
 write_json(inputs/'validation500/source_manifest.json',{'source':'frozen_weekend_HF_archive','samples_sha256':digest(val),'rows':500,'test_accessed':False})
 assets={'train_samples':str(inputs/'train-source/samples.json'),'train_source_manifest':str(inputs/'train-source/source_manifest.json'),'validation_samples':str(inputs/'validation500/samples.json')}
 write_json(ctl/'actual-assets.json',assets)
 bundle=ctl/'bundle'
 if not bundle.exists():
  subprocess.run([sys.executable,str(root/'scripts/prepare_j_identity8.py'),'--output',str(bundle),'--assets',str(ctl/'actual-assets.json'),'--project-root',str(root),'--run-id','j-identity8-weekend-20261204-v1'],check=True)
 job=read_json(bundle/'prepare-training.json')
 if not (Path(job['output'])/'manifest.json').exists():prepare_training(job)
 freeze=read_json(bundle/'freeze-training.json')
 if not (Path(freeze['output'])/'freeze_receipt.json').exists():freeze_training(freeze)
 cfg=read_json(Path(freeze['output'])/'config-stop-200.json');bindings=read_json(Path(freeze['output'])/'bindings.json')
 spec=compile_launch(cfg,bindings)
 for label,value in [('J-fix',cfg),('J-fix.bindings',bindings),('J-fix.launch',spec),('J-fix.resolved',resolve_launch(spec))]:write_json(ctl/(label+'.json'),value)
 stage['actions'].update({'train/'+cfg['run_id']:spec['authorization_identity'],'preflight/'+cfg['run_id']:spec['authorization_identity'],'export/'+cfg['run_id']:spec['authorization_identity']})
 stage['training_stop_ceiling_by_run'][cfg['run_id']]=200
 stage['export_steps_by_run'][cfg['run_id']]=[25,75,125,175,200]
 write_json(ctl/'stage.json',stage)
 write_json(ctl/'Q.model_receipt.json',read_json('/workspace/humanlm-cache/models/Qwen3-8B.export_receipt.json'))
 write_json(ctl/'evaluation-plan.json',{'steps':[0,25,75,125,175,200],'states':list(STATES),'panel_size':500,'initial_reuse_preferred':True})
 pj=read_json(bundle/'preflight.json')
 preflight(cfg,bindings,stage,model_receipt=read_json(pj['model_receipt']),identity_manifest=pj['identity_manifest'],training_manifest=pj['training_manifest'],judge_probe_receipt=None,output=pj['output'],checks_during_training=True)
 print(json.dumps({'ready':True,'run_id':cfg['run_id'],'science_sha256':spec['science_sha256'],'training_job':str(bundle/'train.json'),'checkpoint_steps':[25,75,125,175,200],'gpu_count':8,'formal_horizon':276,'execution_stop':200}),flush=True)
if __name__=='__main__':main()
