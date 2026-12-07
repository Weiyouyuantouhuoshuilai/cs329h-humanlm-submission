#!/usr/bin/env bash
set -euo pipefail
set +x
export PATH="/workspace/humanlm-env/bin:$PATH"
cd "$(dirname "$0")/../.."
# Use this script INSIDE the pinned verl container, not in a generic latestPyTorch template.
python3 - <<'PY'
import importlib.metadata as m,json
from pathlib import Path
import torch,vllm
if not torch.__version__.startswith('2.9.1') or torch.version.cuda!='12.9' or not vllm.__version__.startswith('0.12.1.dev0+g4fd9'):
    raise SystemExit('Base image differs from the audited stack; stop rather than upgrade GPU libraries')
root=Path('artifacts/runpod-migration');root.mkdir(parents=True,exist_ok=True)
(root/'base_environment.json').write_text(json.dumps({'torch':torch.__version__,'vllm':vllm.__version__,'cuda':torch.version.cuda},indent=2))
protected=['torch','vllm','triton','flash-attn','flashinfer-python','torchvision','torchaudio']
lines=[]
for package in protected:
    try:lines.append(package+'=='+m.version(package))
    except m.PackageNotFoundError:pass
(root/'gpu-constraints.txt').write_text('\n'.join(lines)+'\n')
PY
python3 -m pip install -c artifacts/runpod-migration/gpu-constraints.txt 'modal==1.6.4' 'python-dotenv==1.2.1' 'litellm==1.111.0' 'datasets==4.8.5' 'polars==2.2.0' 'transformers==4.57.1' 'wandb==0.31.2' 'anthropic==0.125.0' 'huggingface_hub==0.36.2'
python3 -m pip install --no-deps -e artifacts/training-bootstrap/runtime-v8
python3 - <<'PY'
import json,subprocess
from pathlib import Path
import torch,vllm
p=Path('artifacts/runpod-migration');base=json.loads((p/'base_environment.json').read_text())
if torch.__version__!=base['torch'] or vllm.__version__!=base['vllm']:raise SystemExit('GPU dependency drift')
(p/'installed_environment.json').write_text(json.dumps(base,indent=2))
(p/'pip-freeze.txt').write_text(subprocess.check_output(['python3','-m','pip','freeze'],text=True))
PY
export PYTHONPATH="$PWD/src:$PWD/artifacts/training-bootstrap/runtime-v8:$PWD/artifacts/training-bootstrap/runtime-v8/recipe:$PWD/evaluation"
python3 scripts/runpod.py install-paths
python3 infra/runpod/redirect_hydra_outputs.py
python3 scripts/runpod.py preflight
printf '%s\n' 'Environment andGPU/NCCLpreflight passed. Training has NOT been started.'
