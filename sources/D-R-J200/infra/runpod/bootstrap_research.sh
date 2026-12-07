#!/usr/bin/env bash
set -euo pipefail
set +x
cd "$(dirname "$0")/../.."
case "$PWD" in /workspace/*) ;; *) echo 'Run only inside Pod /workspace' >&2; exit 1;; esac
export PATH="/workspace/humanlm-env/bin:$PATH"
# First restore the recorded environment with create_conda.py + restore_image_python.py.
# This script changes files/environments only, never Pod settings/lifecycle.
python3 - <<'PY'
import importlib.metadata as m,json
from pathlib import Path
import torch,vllm
if not torch.__version__.startswith('2.9.1') or torch.version.cuda!='12.9' or not vllm.__version__.startswith('0.12.1.dev0+g4fd9'):
    raise SystemExit('Recorded GPU stack not restored; inspect before installing anything')
p=Path('artifacts/research-bootstrap');p.mkdir(parents=True,exist_ok=True)
protected=['torch','vllm','triton','flash-attn','flashinfer-python','torchvision','torchaudio']
lines=[]
for package in protected:
    try:lines.append(package+'=='+m.version(package))
    except m.PackageNotFoundError:pass
(p/'gpu-constraints.txt').write_text('\n'.join(lines)+'\n')
PY
python3 -m pip install --no-cache-dir -c artifacts/research-bootstrap/gpu-constraints.txt 'modal==1.6.4' 'python-dotenv==1.2.1' 'litellm==1.111.0' 'datasets==4.8.5' 'polars==2.2.0' 'transformers==4.57.1' 'wandb==0.31.2' 'anthropic==0.125.0' 'huggingface_hub==0.36.2'
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# Explicit public source commits. Never reset or overwrite an existing checkout.
python3 - <<'PY'
from pathlib import Path
import subprocess
sources=[('external/verl-humanlm','https://github.com/verl-project/verl.git','32705dc135c9a4a06f359361b3d394610ad07e0c'),('external/humanlm','https://github.com/zou-group/humanlm.git','6a7dbd3f143fc0a9af599ed7a458fc503341f846')]
for name,url,sha in sources:
    p=Path(name)
    if not p.exists():
        p.mkdir(parents=True);subprocess.run(['git','init','-q',str(p)],check=True)
        subprocess.run(['git','-C',str(p),'remote','add','origin',url],check=True)
        subprocess.run(['git','-C',str(p),'fetch','--depth','1','origin',sha],check=True)
        subprocess.run(['git','-C',str(p),'checkout','--detach','FETCH_HEAD'],check=True)
    if subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip()!=sha:raise SystemExit('Source pin mismatch')
    if subprocess.check_output(['git','-C',str(p),'status','--porcelain'],text=True):raise SystemExit('Source checkout is dirty')
PY
python3 -m humanlm_project.research build-runtime --destination runtime --verl-source external/verl-humanlm --recipe-checkout external/humanlm
python3 -m pip install --no-deps -e runtime
python3 - <<'PY'
# The recovered image site-packages do not carry their original /usr/local/bin scripts.
import sys
from pathlib import Path
from importlib.metadata import distribution
entry=next(e for e in distribution('ray').entry_points if e.group=='console_scripts' and e.name=='ray')
module,function=entry.value.split(':')
target=Path(sys.executable).parent/'ray'
target.write_text('\n'.join(['#!'+sys.executable,'from '+module+' import '+function,'if __name__ == "__main__": '+function+'()'])+'\n')
target.chmod(0o755)
PY
printf '%s\n' 'Environment/runtime prepared. No GPU probe, model download, Judge call or training was launched.'
