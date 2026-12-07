"""Modal SDK adapter, instantiated only after a research-stage authorization guard."""
from pathlib import Path
IMAGE='verlai/verl@sha256:ca9db41d4cc3a4510685e55961062851273c862d7f6c3e9752bcb85dbe5e31d8'
class ModalBackend:
    def __init__(self,root,volume_name,*,single_use=False,generation_concurrency=1,app_name="cs329h-research-evaluation"):
        import modal
        self.modal=modal;root=Path(root)
        self.volume=modal.Volume.from_name(volume_name,create_if_missing=False,version=2)
        image=(modal.Image.from_registry(IMAGE)
            .add_local_dir(root/'src',remote_path='/workspace/src',copy=True,ignore=['**/__pycache__/**'])
            .add_local_dir(root/'evaluation',remote_path='/workspace/evaluation',copy=True,ignore=['**/__pycache__/**'])
            .add_local_file(root/'external/humanlm/humanlm/reward_function.py',remote_path='/workspace/native/reward_function.py',copy=True)
            .add_local_file(root/'external/humanlm/humanlm/utils.py',remote_path='/workspace/native/utils.py',copy=True)
            .add_local_file(root/'configs/training_judges.json',remote_path='/workspace/configs/training_judges.json',copy=True)
            .add_local_file(root/'external/humanlm/humanlm/state_config/r.json',remote_path='/workspace/recipe/state_config/r.json',copy=True)
            .add_local_file(root/'external/humanlm/humanlm/system_prompts/base.txt',remote_path='/workspace/recipe/system_prompts/base.txt',copy=True)
            .add_local_file(root/'external/humanlm/humanlm/reward_function.py',remote_path='/workspace/recipe/reward_function.py',copy=True)
            .env({'PYTHONPATH':'/workspace/src:/workspace/evaluation','HUMANLM_PARSER_SOURCE':'/workspace/native/reward_function.py',
                  'HUMANLM_OFFICIAL_UTILS':'/workspace/native/utils.py','HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
                  'VLLM_CACHE_ROOT':'/workspace/humanlm-cache/vllm','TORCHINDUCTOR_CACHE_DIR':'/workspace/humanlm-cache/torchinductor'}))
        self.image=image;self.app=modal.App(app_name);volume=self.volume
        @self.app.function(image=image,cpu=1,memory=4096,timeout=180,retries=0,serialized=True)
        def cpu_probe():
            import hashlib,torch,vllm,continuation_worker
            from pathlib import Path
            return {'passed':True,'gpu_count':torch.cuda.device_count(),'vllm':vllm.__version__,
                    'parser_sha256':hashlib.sha256(Path('/workspace/native/reward_function.py').read_bytes()).hexdigest()}
        @self.app.function(image=image,gpu='A100-80GB:1',cpu=4,memory=65536,timeout=7200,startup_timeout=180,
                           retries=0,max_containers=generation_concurrency,single_use_containers=single_use,scaledown_window=5,volumes={'/workspace/humanlm-cache':volume},serialized=True)
        def generate(manifest_path,expected_sha):
            import hashlib,subprocess,time
            from pathlib import Path
            from humanlm_project.io import read_json,digest
            from continuation_worker import generate as worker
            volume.reload();m=read_json(manifest_path)
            if time.time()>m['deadline_unix']-120:raise RuntimeError('Evaluation stage deadline reached before model load')
            if digest(m)!=expected_sha:raise ValueError('Transferred manifest mismatch')
            if m['protocol']['native_parser_sha256']!=hashlib.sha256(Path('/workspace/native/reward_function.py').read_bytes()).hexdigest():raise ValueError('Parser/source mismatch')
            with (Path(manifest_path).parent/'gpu_samples.csv').open('a') as gpu:
                monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit','--format=csv,noheader,nounits','--loop=5'],stdout=gpu,stderr=subprocess.DEVNULL)
                try:return worker(manifest_path,volume)
                finally:monitor.terminate();monitor.wait(timeout=10);volume.commit()
        self.fn=generate;self.probe_fn=cpu_probe
    def start(self):
        self.context=self.app.run(detach=True);self.context.__enter__()
    def close(self):self.context.__exit__(None,None,None)
    def probe(self):return self.probe_fn.remote()
    def upload(self,plan):
        import json,tempfile
        model=plan['upload_directories'][0];marker='/'+model['destination'].strip('/')+'/.humanlm_export_identity.json'
        identity={'model_identity':plan['model_identity'],'files_sha256':plan['model_files_sha256']}
        try:old=json.loads(self.read(marker))
        except FileNotFoundError:old=None
        if old is not None and old!=identity:raise ValueError('Immutable Modal model path already contains different weights')
        # An absent marker means no submitted job can depend on this upload.
        # Retrying the same verified partial transfer is safe; never overwrite a different marker.
        with tempfile.TemporaryDirectory() as tmp:
            local=Path(tmp)/'model_identity.json';local.write_text(json.dumps(identity))
            with self.volume.batch_upload(force=True) as batch:
                if old is None:batch.put_directory(model['source'],'/'+model['destination'].lstrip('/'))
                for x in plan['upload_files']:batch.put_file(x['source'],'/'+x['destination'].lstrip('/'))
            if old is None:
                # Publish marker only after the whole model transfer has completed.
                with self.volume.batch_upload(force=False) as batch:batch.put_file(local,marker)
    def spawn(self,remote_manifest,identity):return self.fn.spawn(remote_manifest,identity).object_id
    def get(self,call_id,timeout=0):
        try:return self.modal.FunctionCall.from_id(call_id).get(timeout=timeout)
        except self.modal.exception.FunctionTimeoutError as exc:raise RuntimeError('Remote function timed out; preserve call receipt') from exc
    def read(self,name):
        try:return b''.join(self.volume.read_file('/'+name.lstrip('/')))
        except self.modal.exception.NotFoundError as exc:raise FileNotFoundError(name) from exc
    def cancel(self,call_id):return self.modal.FunctionCall.from_id(call_id).cancel(terminate_containers=True)
