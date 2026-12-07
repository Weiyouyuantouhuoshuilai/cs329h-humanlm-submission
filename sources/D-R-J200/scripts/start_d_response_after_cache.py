#!/usr/bin/env python3
"""After the real frozen cache completes, prepare data and start D response training."""
import os,sys,time,json,subprocess,fcntl
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('HUMANLM_COMPUTE_BACKEND','runpod')
from humanlm_project.io import read_json,write_json,digest
def eligibility_chunk(payload):
 rows,model_path,recipe=payload
 from transformers import AutoTokenizer
 from humanlm_project.research_data import matched_eligibility
 tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True,trust_remote_code=False)
 return matched_eligibility({'C':{'rows':rows,'conditioned':True},'N':{'rows':rows,'conditioned':False}},lambda text:len(tok.encode(text,add_special_tokens=False)),recipe=Path(recipe),max_tokens=5120)
def main():
 C=Path('/workspace/d-response-j200-control-20261205');A=read_json(C/'bundle/assets.json');D=Path(A['storage_root'])
 def status(phase,**kw):
  write_json(C/'preparation-state.json',{'phase':phase,'updated_unix':time.time(),**kw});print(json.dumps({'phase':phase,**kw}),flush=True)
 status('waiting_for_real_training_cache')
 while True:
  c=read_json(C/'cache-state.json') if (C/'cache-state.json').exists() else {}
  if c.get('phase')=='complete':break
  if c.get('phase')=='incomplete_requires_explicit_repair':raise RuntimeError('Cache has explicitly recorded missing rows; preserve and repair before training')
  p=read_json(C/'cache-driver.json')
  if not Path('/proc/'+str(p['pid'])).exists():raise RuntimeError('Cache worker exited before completion; inspect existing log, do not regenerate blindly')
  time.sleep(10)
 from humanlm_project.research_jobs import setup,prepare_training,dispatch
 from humanlm_project import training_data
 from humanlm_project.research_data import map_samples,verify_weekend_training_rows
 from humanlm_project.research_runtime import compile_launch,resolve_launch
 common={'project_root':str(ROOT),'identity_manifest':A['identity_manifest'],'identity_fix':False,'recipe':str(ROOT/'runtime/recipe/humanlm')}
 setup(common);training_data.RECIPE=Path(common['recipe'])
 samples=read_json(A['train_samples']);verify_weekend_training_rows(samples,read_json(A['weekend_training_manifest']))
 cache_file=D/'caches/d200-train.json';cache=read_json(cache_file);expected=read_json(D/'caches/d200-train.expected.json')
 status('preparing_strict5120_common_training_eligibility',source_rows=len(samples),cpu_processes=8)
 rows=map_samples(samples,split='train',cache_records=cache,expected_cache=expected)
 chunks=[rows[i::8] for i in range(8)]
 import multiprocessing
 with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('fork')) as pool:
  parts=list(pool.map(eligibility_chunk,[(rr,A['Q_model_path'],common['recipe']) for rr in chunks]))
 ids=sorted(s for part in parts for s in part['sample_ids'])
 excluded=sorted(s for part in parts for s in part['excluded_ids'])
 eligibility={'sample_ids':ids,'excluded_ids':excluded,'total':len(samples),'eligible':len(ids),'silent_truncation':False,'max_tokens':5120,'lengths':{name:{k:v for part in parts for k,v in part['lengths'][name].items()} for name in ['C','N']},'source_pool_unchanged':True,'policy':'Strict original input limit; exclude overlong conditioned training inputs, do not replace source examples'}
 ep=D/'caches/response-training-eligibility.json';write_json(ep,eligibility)
 cfg=read_json(C/'bundle/config.json');bindings=read_json(C/'bundle/bindings.json')
 data=Path(bindings['train_file']).parent;run=D/'runs'/cfg['run_id'];frozen=D/'frozen'/cfg['run_id']
 status('preparing_training_parquet',source_rows=len(samples),eligible=len(ids),excluded=len(excluded))
 job={**common,'samples_file':A['train_samples'],'source_manifest_file':A['train_source_manifest'],'weekend_training_manifest':A['weekend_training_manifest'],'validation_samples_file':A['validation_samples'],'validation_size':500,'eligibility_file':str(ep),'validation_eligibility_file':str(C/'requested-panel500.json'),'active_tasks':['response'],'conditioning':True,'cache_file':str(cache_file),'expected_cache':expected,'validation_cache_file':A['validation_cache_file'],'expected_validation_cache':A['expected_validation_cache'],'output':str(data)}
 write_json(C/'bundle/prepare-training.json',job)
 prepare_training(job)
 status('freezing_actual_data_cache_config',eligible=len(ids))
 freeze={**common,'config':cfg,'bindings':bindings,'training_manifest':str(data/'manifest.json'),'cache_file':str(cache_file),'checkpoints':[25,75,125,175,200,276],'output':str(frozen)}
 write_json(C/'bundle/freeze-training.json',freeze);dispatch('freeze-training',freeze)
 cfg_file=frozen/'config-stop-200.json';binding_file=frozen/'bindings.json'
 cfg=read_json(cfg_file);bindings=read_json(binding_file);spec=compile_launch(cfg,bindings)
 write_json(C/'D-response.json',cfg);write_json(C/'D-response.bindings.json',bindings)
 with (C/'stage.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);auth=read_json(C/'stage.json')
  for action in ['preflight','train','export']:auth['actions'][action+'/'+cfg['run_id']]=spec['authorization_identity']
  write_json(C/'stage.json',auth)
 write_json(C/'resolved.json',resolve_launch(spec))
 preflight={**common,'config_file':str(cfg_file),'bindings_file':str(binding_file),'model_receipt':A['initial_model_receipt'],'training_manifest':str(data/'manifest.json'),'checks_during_training':True,'output':str(run/'preflight.json')}
 train={**common,'config_file':str(cfg_file),'bindings_file':str(binding_file),'asset_receipt':preflight['output']}
 write_json(C/'bundle/preflight.json',preflight);write_json(C/'bundle/train.json',train)
 env={**os.environ,'HUMANLM_COMPUTE_BACKEND':'runpod','PYTHONPATH':str(ROOT/'src'),'PATH':str(Path(sys.executable).parent)+':'+os.environ.get('PATH',''),'OPENBLAS_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false'}
 args=[sys.executable,'-m','humanlm_project.research_jobs']
 status('queued_after_F1_response200',data_prepared=True,initialization='J-orig200',reference='same J-orig200',optimizer='fresh')
 first=Path('/workspace/f1-response-native-control-20261205')
 first_run=Path('/workspace/humanlm-cache/research/f1-response-native-20261205/runs/f1-response-q-pac200-native-20261205-v1')
 while True:
  if time.time()>=read_json(C/'stage.json')['deadline_unix']:raise RuntimeError('Queued stage operational deadline; no new clock')
  marker=first_run/'latest_checkpointed_iteration.txt'
  proof=first/'training-driver.log'
  result=None
  if proof.exists():
   try:result=json.loads(proof.read_text())
   except (ValueError,OSError):pass
  driver=read_json(first/'training-driver.json') if (first/'training-driver.json').exists() else {}
  stat=Path('/proc')/str(driver.get('pid',0))/'stat'
  alive=stat.exists() and stat.read_text().split()[2]!='Z'
  gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip()
  if marker.exists() and int(marker.read_text())==200 and result and result.get('step')==200 and result.get('world_size')==8 and not alive and not gpu:
   write_json(C/'predecessor_completion.json',{'run':str(first_run),'successful_cli_result':result,'gpu_released':True,'unix_time':time.time()})
   break
  time.sleep(30)
 for script,logname,receipt in [('watch_d_response_endpoints.py','evaluation-watch.log','evaluation-watch-driver.json'),('analyze_d_response_endpoints.py','analysis-watch.log','analysis-driver.json')]:
  with (C/logname).open('a') as log:
   argv=[sys.executable,str(C/script)]
   if script.startswith('watch_'):argv+=['--control',str(C)]
   child=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
  write_json(C/receipt,{'pid':child.pid,'started_unix':time.time()})
 status('integrated_preflight_no_separate_GPU_or_Judge_probe')
 with (C/'preflight.log').open('a') as log:subprocess.run([*args,'preflight','--job',str(C/'bundle/preflight.json'),'--authorization',str(C/'stage.json'),'--execute'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 with (C/'training-driver.log').open('a') as log:
  proc=subprocess.Popen([*args,'train','--job',str(C/'bundle/train.json'),'--authorization',str(C/'stage.json'),'--execute'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
 write_json(C/'training-driver.json',{'pid':proc.pid,'started_unix':time.time()})
 status('training_started',pid=proc.pid,source_rows=len(samples),eligible=len(ids),stop_step=200,initialization='J0/Q',frozen_predictor='D200',input_limit=5120)
if __name__=='__main__':main()
