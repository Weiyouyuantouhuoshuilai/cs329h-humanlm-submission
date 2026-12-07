"""Pod-only pinned model download and immutable export receipt; never called locally."""
import hashlib
from pathlib import Path
from .io import digest,write_json
from .research_execution import authorize,pod_only

def prepare_model(project,model,destination,auth):
    project=pod_only(project);dest=Path(destination).resolve()
    if not dest.is_relative_to('/workspace/humanlm-cache') or dest.exists():raise ValueError('Use a new Pod model-cache directory')
    authorize(auth,action='model/'+model['repository'],identity=digest(model))
    from .research_execution import reserve_stage_fixed_costs
    reserve_stage_fixed_costs(auth)
    if len(model['revision'])!=40:raise ValueError('Fixed model revision required')
    from .credentials import project_environment
    env=project_environment(project,required=('HF_TOKEN',))
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=model['repository'],revision=model['revision'],local_dir=str(dest),token=env['HF_TOKEN'],ignore_patterns=['*.pt','*.bin','*.onnx','*.gguf'])
    files={}
    for p in sorted(dest.rglob('*')):
        if not p.is_file():continue
        if p.is_symlink() or p.name.startswith('.env'):raise ValueError('Unexpected export link/secret')
        with p.open('rb') as stream:h=hashlib.file_digest(stream,'sha256').hexdigest()
        files[str(p.relative_to(dest))]={'bytes':p.stat().st_size,'sha256':h}
    if not any(n.endswith('.safetensors') for n in files) or 'config.json' not in files:raise ValueError('Incomplete safetensors model export')
    manifest={**model,'path':str(dest)}
    receipt={'status':'passed','model':model,'model_identity':digest(manifest),'files':files,'hf_revision':model['revision']}
    write_json(dest.parent/(dest.name+'.export_receipt.json'),receipt)
    return receipt


def prepare_dataset(project,split,destination,auth,*,panel_size=100):
    project=pod_only(project);dest=Path(destination).resolve()
    if split not in ('train','val','test') or not dest.is_relative_to('/workspace') or dest.exists():raise ValueError('Explicit split/new Pod-only destination required')
    spec={'repository':'snap-stanford/humanual-opinion','revision':'26afa1a5cfbc2d4318be56ffe0851c29e1b38b81','split':split,'panel_size':panel_size if split=='val' else None,'train_subset_percent':50 if split=='train' else None}
    authorize(auth,action='dataset/'+split,identity=digest(spec))
    from .research_execution import reserve_stage_fixed_costs
    reserve_stage_fixed_costs(auth)
    from .credentials import project_environment
    env=project_environment(project,required=('HF_TOKEN',))
    from huggingface_hub import snapshot_download
    import datasets
    cache=Path('/workspace/humanlm-cache/public-dataset')/spec['revision']/split
    snapshot_download(repo_id=spec['repository'],repo_type='dataset',revision=spec['revision'],local_dir=str(cache),allow_patterns=[f'data/{split}-*.parquet'],token=env['HF_TOKEN'])
    files=sorted(cache.glob(f'data/{split}-*.parquet'))
    if not files:raise ValueError('Pinned split files missing')
    ds=datasets.Dataset.from_parquet([str(p) for p in files])
    expected={'train':37791,'val':1177,'test':3364}[split]
    if len(ds)!=expected:raise ValueError('Pinned dataset cardinality differs')
    rows=[]
    # Use native datasets.shuffle exactly, preserve a source index column for identity.
    indexed=ds.add_column('__research_source_index',list(range(len(ds))))
    if split=='train':indexed=indexed.shuffle(seed=42).select(range(len(indexed)//2))
    for raw in indexed:
        idx=raw.pop('__research_source_index');h=digest(raw)
        sid=digest({'revision':spec['revision'],'split':split,'row_index':idx,'row_hash':h})
        rows.append({'sample_id':sid,'source_row':idx,'row_hash':h,**raw})
    if split=='val':
        if panel_size not in (40,50,100,500,1177):raise ValueError('Unsupported nested panel size')
        rows.sort(key=lambda row:digest({'seed':329,'sample_id':row['sample_id']}));rows=rows[:panel_size]
    dest.mkdir(parents=True)
    write_json(dest/'samples.json',rows)
    receipt={'source':spec,'source_rows':len(ds),'selected_rows':len(rows),'samples_sha256':digest(rows),
             'sample_ids':[row['sample_id'] for row in rows],'selection':'shuffle42_take50percent' if split=='train' else 'sha256_seed329_nested' if split=='val' else 'all_rows_frozen_test'}
    write_json(dest/'source_manifest.json',receipt)
    return {k:v for k,v in receipt.items() if k!='sample_ids'}


def restore_evidence(project,destination,auth):
    import subprocess,sys
    from .io import read_json
    project=pod_only(project);dest=Path(destination).resolve()
    index=read_json(project/'research/assets_archive.json')
    if not dest.is_relative_to('/workspace') or dest.exists():raise ValueError('Restore to a new isolated Pod directory')
    authorize(auth,action='restore-data',identity=digest(index))
    from .research_execution import reserve_stage_fixed_costs
    reserve_stage_fixed_costs(auth)
    subprocess.run([sys.executable,str(project/'scripts/restore_audit_backup.py'),'--index',str(project/'research/assets_archive.json'),'--destination',str(dest),'--env-file',str(project/'.env'),'--execute'],check=True)
    return {'restored':str(dest),'revision':index['audit']['revision'],'latest_research_code_overwritten':False}
