"""CPU-only remote coordinator; no weights or raw datasets staged locally."""
from pathlib import Path
class CalibrationBackend:
 def __init__(self,root,values):
  import modal
  root=Path(root);self.volume=modal.Volume.from_name('cs329h-humanlm-training',create_if_missing=False,version=2);volume=self.volume
  self.app=modal.App('cs329h-open-judge-calibration')
  image=(modal.Image.debian_slim(python_version='3.12').pip_install('requests==2.32.3','numpy==2.2.6','jinja2==3.1.6')
   .add_local_dir(root/'src',remote_path='/workspace/src',copy=True,ignore=['**/__pycache__/**'])
   .add_local_file(root/'external/humanlm/humanlm/utils.py',remote_path='/workspace/native/utils.py',copy=True)
   .env({'PYTHONPATH':'/workspace/src','HUMANLM_OFFICIAL_UTILS':'/workspace/native/utils.py'}))
  @self.app.function(image=image,cpu=2,memory=8192,timeout=10800,retries=0,max_containers=1,scaledown_window=5,volumes={'/workspace/humanlm-cache':volume},secrets=[modal.Secret.from_dict({'OPENROUTER_API_KEY':values['OPENROUTER_API_KEY']})],serialized=True)
  def execute(spec):
   from humanlm_project.open_judge_calibration import run,REGISTRY
   return run(spec,volume,models={name:REGISTRY[name] for name in spec['judges']})
  @self.app.function(image=image,cpu=2,memory=8192,timeout=600,retries=0,max_containers=1,scaledown_window=5,volumes={'/workspace/humanlm-cache':volume},serialized=True)
  def analyze(spec):
   import time
   from humanlm_project.io import read_json,read_jsonl,digest,write_json
   from humanlm_project.open_judge_calibration import compare,audit_recorded_requests,REGISTRY
   from pathlib import Path
   if time.time()>=spec['deadline_unix']:raise PermissionError('Original stage deadline reached')
   volume.reload();out=Path('/workspace/humanlm-cache/research')/spec['stage_id']
   if read_json(out/'status.json')['phase'] not in ('completed','stopped'):raise RuntimeError('Wait for scorer before refreshing final aggregates')
   source=Path('/workspace/humanlm-cache/research/rq1-public-qh-20261130')
   samples=read_json(source/'v500/Q/samples.json')
   if len(samples)!=500 or digest(samples)!=digest(read_json(source/'v500/H/samples.json')):raise ValueError('Frozen paired panel changed')
   reference={m:read_json(source/'v500'/m/'combined_scores.json') for m in ('Q','H')}
   gens={m:read_jsonl(source/'v500'/m/'generations.jsonl') for m in ('Q','H')}
   models={name:REGISTRY[name] for name in spec['judges']}
   result=compare(out,reference,samples,gens,models=models);result['request_audit']=audit_recorded_requests(source,out,models=models);write_json(out/'comparison.json',result);volume.commit();return result
  self.analyze=analyze
  self.execute=execute
 def start(self):self.context=self.app.run(detach=True);self.context.__enter__()
 def close(self):self.context.__exit__(None,None,None)
