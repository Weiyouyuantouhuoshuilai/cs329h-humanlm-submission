"""One GPU, one disjoint frozen request shard; never calls a Judge."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'evaluation'))
p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--gpu',required=True);a=p.parse_args()
os.environ.update(CUDA_VISIBLE_DEVICES=a.gpu,HUMANLM_COMPUTE_BACKEND='runpod',HUMANLM_CACHE_ROOT='/workspace/humanlm-cache',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',VLLM_CACHE_ROOT='/workspace/humanlm-cache/vllm',TORCHINDUCTOR_CACHE_DIR='/workspace/humanlm-cache/torchinductor')
from humanlm_project.io import read_json,write_json
from humanlm_project.runpod_runtime import LocalVolume,clock_remaining
from humanlm_project.training_runtime import require_authorization
from joint_runtime import generate
cfg=read_json(ROOT/'configs/runpod/opinion_joint.json');require_authorization(cfg,ROOT/cfg['authorization_file']);clock_remaining(cfg)
manifest=read_json(a.manifest);assert manifest['target']=='paper_test' and manifest['checkpoint_step']==175
result=generate(cfg,Path(a.manifest),LocalVolume(),1800)
write_json(Path(a.manifest).parent/'generation_result.json',result);print(json.dumps(result),flush=True)
