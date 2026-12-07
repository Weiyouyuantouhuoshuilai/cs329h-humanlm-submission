export PATH="/workspace/humanlm-env/bin:$PATH"
export HUMANLM_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$HUMANLM_REPO/src:$HUMANLM_REPO/artifacts/training-bootstrap/runtime-v8:$HUMANLM_REPO/artifacts/training-bootstrap/runtime-v8/recipe:$HUMANLM_REPO/evaluation${PYTHONPATH:+:$PYTHONPATH}"
export HUMANLM_COMPUTE_BACKEND=runpod
export HF_HOME=/workspace/humanlm-cache/huggingface
export VLLM_CACHE_ROOT=/workspace/humanlm-cache/vllm
export TORCHINDUCTOR_CACHE_DIR=/workspace/humanlm-cache/torchinductor

export HUMANLM_CACHE_ROOT=/workspace/humanlm-cache
