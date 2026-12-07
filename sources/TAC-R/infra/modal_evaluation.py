"""One-card exported-checkpoint generation; API judging stays off the GPU."""
import json,os
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1]
app=modal.App('cs329h-humanlm-evaluation')
volume=modal.Volume.from_name('cs329h-humanlm-training',create_if_missing=False,version=2)
if modal.is_local():
    from humanlm_project.io import read_json
    from humanlm_project.training_runtime import require_authorization
    cfg=read_json(os.environ['HUMANLM_SCIENTIFIC_CONFIG'])
    require_authorization(cfg,ROOT/cfg['authorization_file'])
    from infra.modal_train import image as training_image
    image=training_image.add_local_dir(ROOT/'evaluation',remote_path='/workspace/evaluation',copy=True).env({'PYTHONPATH':'/workspace/evaluation:/workspace/src:/workspace/verl:/workspace/verl/recipe','HF_HUB_DISABLE_TELEMETRY':'1'})
else:
    image=modal.Image.from_registry('verlai/verl@sha256:ca9db41d4cc3a4510685e55961062851273c862d7f6c3e9752bcb85dbe5e31d8')
options=dict(image=image,gpu='A100-80GB:1',cpu=4,memory=65536,startup_timeout=180,retries=0,max_containers=1,volumes={'/cache':volume})
@app.function(**options,timeout=1800)
def generate_panel(config,manifest_path):
    import sys
    sys.path.insert(0,'/workspace/evaluation')
    from joint_runtime import generate
    volume.reload()
    return generate(config,manifest_path,volume,1800)
@app.function(**options,timeout=7200)
def generate_test(config,manifest_path):
    import sys
    sys.path.insert(0,'/workspace/evaluation')
    from joint_runtime import generate
    volume.reload()
    return generate(config,manifest_path,volume,7200)
@app.local_entrypoint()
def main(target:str):
    path=f"/cache/runs/{cfg['run_id']}/evaluations/{target}/manifest.json"
    fn=generate_test if target=='paper_test' else generate_panel
    result=fn.remote(cfg,path)
    from humanlm_project.io import write_json
    destination=ROOT/cfg['preflight_dir']/'evaluations'/target
    write_json(destination/'remote_generation_result.json',result)
    print(json.dumps(result))
