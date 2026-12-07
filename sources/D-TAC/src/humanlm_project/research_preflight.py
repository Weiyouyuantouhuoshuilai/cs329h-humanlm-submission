"""Actual Pod-only asset/tokenizer/NCCL acceptance, no model weight forward pass."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
from .io import digest,read_json,write_json
from .research_execution import authorize,pod_only,source_fingerprint
from .research_runtime import compile_launch,resolve_launch

def preflight(config,bindings,auth,*,model_receipt,identity_manifest,training_manifest,judge_probe_receipt,output,checks_during_training=False):
    project=pod_only(bindings['project_root']);spec=compile_launch(config,bindings)
    authorize(auth,action='preflight/'+config['run_id'],identity=spec['authorization_identity'])
    from .research_execution import reserve_stage_fixed_costs
    reserve_stage_fixed_costs(auth)
    if spec['missing_assets']:raise ValueError('Freeze actual data/cache/identity hashes in the config')
    if checks_during_training:
        pass  # Same startup checks are verified by actual training; no separate paid probe
    else:
        probe=read_json(judge_probe_receipt)
        if probe.get('passed') is not True or probe.get('stage_id')!=auth['stage_id'] or probe.get('judge_config_sha256')!=digest(read_json(project/'configs/training_judges.json')):raise ValueError('Matching CPU Judge access probe required before allocating training GPUs')
    from .identity import configure_manifest,identity_fingerprint,_mapping
    from .identity_mode import set_identity_fix
    set_identity_fix(config['science'].get('identity_fix',True))
    configure_manifest(identity_manifest);_mapping('train');_mapping('evaluation')
    if identity_fingerprint()['manifest_sha256']!=config['science']['identity_manifest_sha256']:raise ValueError('Identity manifest fingerprint mismatch')
    tm=read_json(training_manifest)
    if tm.get('identity',{}).get('identity_fix',True)!=config['science'].get('identity_fix',True):
        raise ValueError('Training data identity mode differs from the run')
    if digest(tm)!=config['science']['training_manifest_sha256']:raise ValueError('Training manifest hash mismatch')
    for key in ('train_file','val_file'):
        p=Path(bindings[key]);entry=tm['files'][p.name]
        with p.open('rb') as stream:h=hashlib.file_digest(stream,'sha256').hexdigest()
        if h!=entry['sha256'] or p.stat().st_size!=entry['bytes']:raise ValueError('Frozen data file differs')
    from .research_cloud import verify_model_export
    if model_receipt.get('model')!=config['science']['initial_model']:raise ValueError('Initialization revision mismatch')
    verify_model_export(bindings['model_path'],model_receipt)
    runtime=Path(spec['cwd'])
    from .training_baseline import runtime_profile,LEGACY
    overlay=read_json(runtime/'project_overlay.json')
    if overlay.get('runtime_profile',LEGACY)!=runtime_profile(config['science']):
        raise ValueError('Build the selected runtime profile before training')
    os.environ['HUMANLM_OFFICIAL_UTILS']=str(runtime/'recipe/humanlm/utils.py')
    for p in (runtime,runtime/'recipe',project/'src'):
        if str(p) not in sys.path:sys.path.insert(0,str(p))
    import torch,vllm
    resolved=resolve_launch(spec)
    from omegaconf import OmegaConf
    from .training_runtime import load_training_tokenizer
    if resolved['data']['custom_cls']['name']=='StateDataset':
        from recipe.humanlm.state_dataset import StateDataset as Dataset
    else:
        from .research_dataset import ResearchStateDataset as Dataset
    previous=Path.cwd()
    try:
        os.chdir(runtime)
        tokenizer=load_training_tokenizer(bindings['model_path'],False,resolved['actor_rollout_ref']['model']['custom_chat_template'])
        ds=Dataset(resolved['data']['train_files'],tokenizer,OmegaConf.create(resolved['data']))
        actual_ids=[info['research_sample_id'] for info in ds.dataframe['extra_info']]
        if actual_ids!=tm['ids']:raise ValueError('Native dataloader filtered/reordered frozen samples; rebuild common eligibility before training')
        batches_per_epoch=len(ds)//32
        if batches_per_epoch<config['execution']['stop_step']:raise ValueError('Frozen dataset too small for authorized one-epoch prefix')
        checked=[]
        for task_index,task in enumerate(config['science']['active_tasks']):
            index=task_index*ds._original_len;row=ds[index]
            ids=row['raw_prompt_ids'];decoded=tokenizer.decode(ids,skip_special_tokens=False)
            if row['extra_info']['state_name']!=task or len(ids)>5120:raise ValueError('Actual task/tokenized prompt mismatch')
            if config['science']['conditioning']:
                bundle=row['extra_info']['research_state_cache']['states']
                if json.dumps(bundle,ensure_ascii=False,sort_keys=True) not in decoded:raise ValueError('State bundle missing from actual actor tokens')
            checked.append({'task':task,'input_tokens':len(ids),'prompt_token_ids_sha256':digest(list(ids))})
    finally:os.chdir(previous)
    env={**os.environ,'CUDA_VISIBLE_DEVICES':spec['environment_template']['CUDA_VISIBLE_DEVICES']}
    if not checks_during_training:
        probe=subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone',f"--nproc_per_node={len(config['resources']['gpu_ids'])}",str(project/'research/gpu_nccl_probe.py')],env=env,capture_output=True,text=True,timeout=180)
        if probe.returncode:raise RuntimeError('Selected-world NCCL probe failed; inspect private output')
    receipt={'status':'passed','config_sha256':spec['config_sha256'],'science_sha256':spec['science_sha256'],'resources_sha256':spec['resources_sha256'],'bindings_sha256':spec['bindings_sha256'],
             'source_sha256':source_fingerprint(project,runtime),'data_files':tm['files'],'model_receipt':model_receipt,'native_imports':'passed','gpu_nccl':'pending_first_training_step' if checks_during_training else 'passed','model_revision':'passed','identity_data':'passed',
             'rendered_prompts':'passed','resolved_config':'passed','checked_prompts':checked,'torch':torch.__version__,'vllm':vllm.__version__,
             'training_batches_per_epoch':batches_per_epoch,'gpu_count':len(config['resources']['gpu_ids']),'actual_parameter_update':'pending_first_training_step',
             'checks_during_training':checks_during_training,'judge_access':'pending_first_training_reward' if checks_during_training else 'passed_probe'}
    write_json(output,receipt);return receipt
