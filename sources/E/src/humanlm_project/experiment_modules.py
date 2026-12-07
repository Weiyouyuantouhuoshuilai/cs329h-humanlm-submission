"""Small, free experiment descriptors and C-to-D lineage checks; no paid launcher."""
import argparse,copy,json
from pathlib import Path
from .io import digest,read_json

def describe(spec):
    if spec.get('schema')!=1:raise ValueError('Unsupported experiment descriptor')
    unresolved=[]
    if spec.get('experiment_id')=='rq2-D-from-C-v1':
        if spec['parent_response']['condition']!='C' or spec['parent_response']['checkpoint']!='final' or spec['parent_response']['initialization']!='weights_only_new_run':raise ValueError('D must initialize a new run from C final weights')
        if not spec['response']['step0_evaluation_required'] or not spec['state_predictor']['freeze_before_response']:raise ValueError('D requires frozen predictor and response step0 evaluation')
        for section,keys in [('state_predictor',['initial_model','training_steps']),('response',['training_steps','KL_reference','optimizer_policy'])]:
            unresolved.extend(section+'.'+key for key in keys if spec[section].get(key) is None)
    return {'experiment_id':spec['experiment_id'],'unresolved':unresolved,'execution_ready':False,
            'paid_execution_approved':False,'descriptor_sha256':digest(spec),'model_or_API_calls':0}

def bind_C_final(spec,parent_config,export_receipt):
    describe(spec)
    model=export_receipt.get('model',{});files=export_receipt.get('files',{})
    if parent_config.get('condition')!='C' or model.get('run_id')!=parent_config['run_id'] or model.get('step')!=parent_config['science']['horizon']:
        raise ValueError('D parent must be C final checkpoint, not an intermediate/other run')
    if export_receipt.get('status')!='passed' or model.get('source_science_sha256')!=digest(parent_config['science']) or model.get('weights_manifest_sha256')!=digest(files) or export_receipt.get('model_identity')!=digest(model) or not files:
        raise ValueError('C export identity/science/weights proof mismatch')
    if not Path(model['path']).is_relative_to('/workspace/humanlm-cache'):raise ValueError('C weights remain remote')
    result=copy.deepcopy(spec);result['parent_response']['model']=copy.deepcopy(model)
    result['parent_response']['export_receipt_sha256']=digest(export_receipt)
    return {'spec':result,'C_parent_bound':True,'step0_model_identity':digest(model),'resume_C_optimizer':False,
        'unresolved':describe(result)['unresolved'],'execution_ready':False,'model_or_API_calls':0}

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['describe','bind-C'])
    parser.add_argument('--spec',required=True);parser.add_argument('--parent-config');parser.add_argument('--export-receipt')
    args=parser.parse_args(argv);spec=read_json(args.spec)
    if args.command=='describe':result=describe(spec)
    else:
        if not args.parent_config or not args.export_receipt:parser.error('bind-C requires actual parent config and export receipt')
        result=bind_C_final(spec,read_json(args.parent_config),read_json(args.export_receipt))
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
