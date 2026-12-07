"""Reuse the audited one-card generator while RunPod training remains uninterrupted."""
import json,os,sys,uuid
from pathlib import Path
import modal
from humanlm_project.io import read_json,write_json,digest
from humanlm_project.credentials import project_environment
from humanlm_project.training_runtime import require_authorization
from humanlm_project.budget import Ledger
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'evaluation'))
from joint_runtime import read_jsonl
app=modal.App('cs329h-runpod-checkpoint-evaluation')
volume=modal.Volume.from_name('cs329h-humanlm-training',create_if_missing=False,version=2)
if modal.is_local():
    cfg=read_json(ROOT/'configs/runpod/opinion_joint.json')
    require_authorization(cfg,ROOT/cfg['authorization_file'])
    from infra.modal_evaluation import image as existing_image
    image=existing_image.env({'HUMANLM_CACHE_ROOT':'/workspace/humanlm-cache','HUMANLM_COMPUTE_BACKEND':'modal-evaluation','VLLM_CACHE_ROOT':'/workspace/humanlm-cache/vllm','TORCHINDUCTOR_CACHE_DIR':'/workspace/humanlm-cache/torchinductor'})
else:image=modal.Image.from_registry('verlai/verl@sha256:ca9db41d4cc3a4510685e55961062851273c862d7f6c3e9752bcb85dbe5e31d8')
@app.function(image=image,gpu='A100-80GB:1',cpu=4,memory=65536,timeout=1800,startup_timeout=180,retries=0,max_containers=1,scaledown_window=5,volumes={'/workspace/humanlm-cache':volume})
def generate_existing_panel(config,manifest):
    sys.path.insert(0,'/workspace/evaluation')
    from joint_runtime import generate
    volume.reload()
    path=Path('/workspace/humanlm-cache/runs')/config['run_id']/'evaluations'/manifest['target']/'manifest.json'
    if read_json(path)!=manifest:raise RuntimeError('Transferred manifest mismatch')
    return generate(config,path,volume,1800)
@app.local_entrypoint()
def main(target:str):
    if target not in [f'checkpoint_{n}' for n in cfg['blog_evaluation_steps']]:raise ValueError('Only existing six Blog panels are allowed')
    base=ROOT/cfg['preflight_dir'];out=base/'evaluations'/target
    manifest=read_json(out/'manifest.json');step=int(target.rsplit('_',1)[1])
    if manifest['parent_config_sha256']!=digest(cfg) or manifest['sample_count']!=500:raise RuntimeError('Unfrozen panel')
    ledger=Ledger(base/'evaluation_gpu_budget.json',limit=25,reserve=0)
    # Reserve timeout/startup CPU+RAM+GPU, conservatively rounded up. Never reset on failure.
    attempt='modal-runpod-'+target+'-'+uuid.uuid4().hex
    ledger.reserve_cost(attempt,2.0,'single-gpu-evaluation-with-cpu-ram')
    write_json(out/'external_call_attempt.json',{'attempt_id':attempt,'reserved_compute_usd':2.0,'gpu_count':1})
    run=Path('/workspace/humanlm-cache/runs')/cfg['run_id'];prefix='/runs/'+cfg['run_id']
    with volume.batch_upload(force=False) as batch:
        batch.put_directory(run/f'export_step_{step}',prefix+f'/export_step_{step}')
        batch.put_file(run/f'export_verification_step_{step}.json',prefix+f'/export_verification_step_{step}.json')
        batch.put_file(out/'manifest.json',prefix+'/evaluations/'+target+'/manifest.json')
        batch.put_file(out/'generation_requests.jsonl',prefix+'/evaluations/'+target+'/generation_requests.jsonl')
    call=generate_existing_panel.spawn(cfg,manifest)
    try:result=call.get(timeout=2100)
    except BaseException:
        call.cancel(terminate_containers=True)
        raise
    for name in ['generations.jsonl','generation_result.json','gpu_samples.csv','no_repeat_runtime.jsonl']:
        try:(out/name).write_bytes(b''.join(volume.read_file(prefix+'/evaluations/'+target+'/'+name)))
        except (FileNotFoundError,modal.exception.NotFoundError):pass
    if result.get('records')!=500 or len(read_jsonl(out/'generations.jsonl'))!=500:raise RuntimeError('Incomplete generation; preserve outputs and reservation')
    write_json(out/'remote_generation_result.json',result)
    write_json(out/'external_generation_transport.json',{'provider':'Modal','gpu':'A100-80GB','gpu_count':1,'training_interrupted':False,'same_manifest':True,'result':result,'reserved_compute_usd':2})
    print(json.dumps(result))
