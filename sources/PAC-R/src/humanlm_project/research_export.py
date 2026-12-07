"""CPU export of an explicitly selected committed native checkpoint on Pod."""
import hashlib,os,subprocess,sys
from pathlib import Path
from .io import digest,write_json,read_json
from .research_execution import authorize,pod_only,reserve_stage_fixed_costs,checkpoint_receipt,source_fingerprint
from .research_runtime import compile_launch

def export(config,bindings,auth,step,destination):
    project=pod_only(bindings['project_root']);spec=compile_launch(config,bindings)
    authorize(auth,action='export/'+config['run_id'],identity=spec['authorization_identity'])
    if step not in auth['export_steps_by_run'].get(config['run_id'],[]):raise PermissionError('Checkpoint export step outside approved scope')
    out=Path(destination).resolve();base=Path(config['resources']['storage_root'])/'runs'/config['run_id'];checkpoint=base/f'global_step_{step}'
    if not out.is_relative_to(base) or out.exists():raise ValueError('Export to a new directory within this Pod run only')
    reserve_stage_fixed_costs(auth)
    runtime_sha=source_fingerprint(project,bindings['runtime_root'])
    saved=read_json(base/'research_run_identity.json')
    if saved!={'science_sha256':spec['science_sha256'],'runtime_sha256':runtime_sha,'world_size':len(config['resources']['gpu_ids'])}:raise ValueError('Run source/science identity differs')
    cp=checkpoint_receipt(checkpoint,world_size=len(config['resources']['gpu_ids']),science_sha256=spec['science_sha256'],runtime_sha256=runtime_sha)
    env={**os.environ,**spec['environment_template'],'CUDA_VISIBLE_DEVICES':'','HF_HUB_OFFLINE':'1','WANDB_MODE':'disabled'}
    subprocess.run([sys.executable,'-m','verl.model_merger','merge','--backend','fsdp','--local_dir',str(checkpoint/'actor'),'--target_dir',str(out),'--use_cpu_initialization'],env=env,cwd=bindings['runtime_root'],check=True)
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained(bindings['model_path'],local_files_only=True,trust_remote_code=False).save_pretrained(out)
    files={}
    for p in sorted(out.rglob('*')):
        if not p.is_file():continue
        if p.is_symlink():raise ValueError('Unexpected model export symlink')
        with p.open('rb') as stream:h=hashlib.file_digest(stream,'sha256').hexdigest()
        files[str(p.relative_to(out))]={'bytes':p.stat().st_size,'sha256':h}
    if not any(n.endswith('.safetensors') for n in files):raise ValueError('No model tensors exported')
    model={'kind':'training_export','run_id':config['run_id'],'step':step,'source_science_sha256':spec['science_sha256'],'weights_manifest_sha256':digest(files),'path':str(out)}
    delta=sample_parameter_delta(bindings['model_path'],out)
    receipt={'status':'passed','parameter_delta_probe':delta,'model':model,'model_identity':digest(model),'files':files,'full_checkpoint_receipt_sha256':digest(cp)}
    write_json(base/f'export_verification_step_{step}.json',receipt)
    return receipt


def sample_parameter_delta(initial,exported,max_tensors=64):
    """Memory-map small slices; never instantiate an8B model or copy checkpoints."""
    import json
    from safetensors import safe_open
    def index(directory):
        directory=Path(directory);p=directory/'model.safetensors.index.json'
        if p.exists():return json.loads(p.read_text())['weight_map']
        p=directory/'model.safetensors'
        with safe_open(p,framework='pt',device='cpu') as f:return {k:p.name for k in f.keys()}
    left,right=index(initial),index(exported);names=sorted(set(left)&set(right));checked=0;changed=0;maximum=0.
    stride=max(1,len(names)//max_tensors)
    for name in names[::stride][:max_tensors]:
        with safe_open(Path(initial)/left[name],framework='pt',device='cpu') as a,safe_open(Path(exported)/right[name],framework='pt',device='cpu') as b:
            aa,bb=a.get_slice(name),b.get_slice(name);shape=aa.get_shape()
            if shape!=bb.get_shape():raise ValueError('Export tensor shape differs from initialization')
            if not shape:continue
            slices=tuple(slice(v//2,min(v,v//2+4)) for v in shape)
            x,y=aa[slices].float(),bb[slices].float();diff=(x-y).abs();checked+=x.numel();changed+=int((diff>0).sum());maximum=max(maximum,float(diff.max()))
    return {'status':'passed' if changed else 'inconclusive_sample_unchanged','checked_values':checked,'changed_values':changed,'max_abs_difference':maximum,
            'scope':'sampled parameter evidence, not a full tensor equality test'}
