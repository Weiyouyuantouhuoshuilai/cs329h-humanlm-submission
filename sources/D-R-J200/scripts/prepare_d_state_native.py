#!/usr/bin/env python3
"""Prepare D state-only training jobs; never train or call a model/Judge."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.rq2_d import configuration,validate
from humanlm_project.research_runtime import compile_launch
from humanlm_project.io import read_json,write_json
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',required=True,type=Path)
p.add_argument('--assets',required=True,type=Path)
p.add_argument('--project-root',default='/workspace/cs329h-d-state-20261204')
p.add_argument('--runtime-root',default='/workspace/cs329h-weekend/runtime')
p.add_argument('--storage-root',default='/workspace/humanlm-cache/research/d-native-20261204')
p.add_argument('--run-id',default='d-state-q-native-20261204-v1')
p.add_argument('--stop-step',type=int,default=200)
a=p.parse_args()
if a.output.exists():p.error('Use a new bundle directory')
assets=read_json(a.assets)
cfg=configuration('state',a.run_id)
cfg['resources'].update(gpu_ids=list(range(8)),storage_root=a.storage_root)
cfg['science']['identity_fix']=False
cfg['execution']['stop_step']=a.stop_step
validate(cfg)
data=a.storage_root+'/data/'+a.run_id
frozen=a.storage_root+'/frozen/'+a.run_id
run=a.storage_root+'/runs/'+a.run_id
binding=read_json(ROOT/'research/bindings/slot-a.example.json')
binding.update(project_root=a.project_root,runtime_root=a.runtime_root,model_path=assets['Q_model_path'],
               train_file=data+'/train.parquet',val_file=data+'/validation500.parquet',
               validation_size=500,ray_cpus=32,checkpoint_frequency=25,checkpoint_keep=2)
compile_launch(cfg,binding)
base={'project_root':a.project_root,'identity_manifest':assets['identity_manifest'],
      'identity_fix':False,'recipe':a.runtime_root+'/recipe/humanlm'}
prepare={**base,'samples_file':assets['train_samples'],'source_manifest_file':assets['train_source_manifest'],
         'weekend_training_manifest':assets['weekend_training_manifest'],
         'validation_samples_file':assets['validation_samples'],'validation_size':500,
         'active_tasks':cfg['science']['active_tasks'],'conditioning':False,'output':data}
freeze={**base,'config':cfg,'bindings':binding,'training_manifest':data+'/manifest.json',
        'checkpoints':[25,75,125,175,200,225,250,276],'output':frozen}
preflight={**base,'config_file':frozen+'/config-stop-'+str(a.stop_step)+'.json','bindings_file':frozen+'/bindings.json',
           'model_receipt':assets['Q_model_receipt'],'training_manifest':data+'/manifest.json',
           'checks_during_training':True,'output':run+'/preflight.json'}
train={**base,'config_file':preflight['config_file'],'bindings_file':preflight['bindings_file'],
       'asset_receipt':preflight['output']}
a.output.mkdir(parents=True)
for name,value in [('config.json',cfg),('bindings.json',binding),('prepare-training.json',prepare),
                   ('freeze-training.json',freeze),('preflight.json',preflight),('train.json',train),
                   ('evaluation-plan.proposed.json',{'steps':[0,25,75,125,175,200],'panel_size':500,
                     'tasks':['response',*cfg['science']['active_tasks']],'base_reuse_source':assets['base_eval'],
                     'response_stage_included':False,'paid_execution_approved':False})]:
 write_json(a.output/name,value)
print(json.dumps({'bundle':str(a.output),'condition':'D-state','initial_model':cfg['science']['initial_model'],
 'horizon':276,'execution_stop':a.stop_step,'gpus':8,'panel_size':500,'identity_fix':False,'new_paid_calls':0,
 'response_stage_included':False,'paid_execution_approved':False}))
