"""Reuse the verified image for single-card asynchronous continuation evaluation."""
import os,sys,subprocess
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'evaluation')]
from humanlm_project.io import read_json
app=modal.App('cs329h-opinion550-rq1-evaluation');volume=modal.Volume.from_name('cs329h-humanlm-training',create_if_missing=False,version=2)
if modal.is_local():
 os.environ['HUMANLM_SCIENTIFIC_CONFIG']=str(ROOT/'configs/continuation/opinion_550.json')
 from infra.modal_evaluation import image as verified_image
 image=verified_image.env({'HUMANLM_CACHE_ROOT':'/workspace/humanlm-cache','VLLM_CACHE_ROOT':'/workspace/humanlm-cache/vllm','TORCHINDUCTOR_CACHE_DIR':'/workspace/humanlm-cache/torchinductor','HUMANLM_COMPUTE_BACKEND':'modal-evaluation'})
else:image=modal.Image.from_registry('verlai/verl@sha256:ca9db41d4cc3a4510685e55961062851273c862d7f6c3e9752bcb85dbe5e31d8')
@app.function(image=image,cpu=1,memory=4096,timeout=180,retries=0)
def cpu_probe():
 sys.path.insert(0,'/workspace/evaluation')
 import torch,vllm,continuation_worker
 from rq1_direct import parse_state
 assert parse_state('<belief>probe</belief>','belief')['value']=='probe'
 return {'passed':True,'torch':torch.__version__,'vllm':vllm.__version__,'gpu_count':torch.cuda.device_count(),'judge_calls':0}
@app.function(image=image,gpu='A100-80GB:1',cpu=4,memory=65536,timeout=7200,startup_timeout=180,retries=0,max_containers=8,scaledown_window=5,volumes={'/workspace/humanlm-cache':volume})
def generate_existing(manifest_path):
 sys.path.insert(0,'/workspace/evaluation');from continuation_worker import generate
 volume.reload();out=Path(manifest_path).parent
 with (out/'gpu_samples.csv').open('a') as file:
  monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit','--format=csv,noheader,nounits','--loop=5'],stdout=file,stderr=subprocess.DEVNULL)
  try:return generate(manifest_path,volume)
  finally:monitor.terminate();monitor.wait(timeout=10);volume.commit()
