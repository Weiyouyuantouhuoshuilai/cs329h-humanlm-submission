"""Small CPU-only A cache verification; no API secret, GPU, model loader or payload download."""
from pathlib import Path
class AReuseBackend:
    def __init__(self,root):
        import modal
        root=Path(root);self.app=modal.App('cs329h-A-cache-verification')
        volume=modal.Volume.from_name('cs329h-humanlm-training',create_if_missing=False,version=2)
        image=(modal.Image.debian_slim(python_version='3.12').pip_install('jinja2==3.1.6')
            .add_local_dir(root/'src',remote_path='/workspace/project/src',copy=True,ignore=['**/__pycache__/**'])
            .add_local_file(root/'configs/training_judges.json',remote_path='/workspace/project/configs/training_judges.json',copy=True)
            .add_local_file(root/'external/humanlm/humanlm/utils.py',remote_path='/workspace/recipe/utils.py',copy=True)
            .add_local_file(root/'external/humanlm/humanlm/state_config/r.json',remote_path='/workspace/recipe/state_config/r.json',copy=True)
            .env({'PYTHONPATH':'/workspace/project/src','HUMANLM_OFFICIAL_UTILS':'/workspace/recipe/utils.py'}))
        @self.app.function(image=image,cpu=1,memory=4096,timeout=600,retries=0,max_containers=1,
            scaledown_window=5,volumes={'/workspace/humanlm-cache':volume},serialized=True)
        def verify(spec):
            import time
            from humanlm_project.judge_profile import profile_identity
            if spec.get('approved') is not True or spec.get('scope')!='A-cache-only' or spec.get('judges_sha256')!=profile_identity():
                raise PermissionError('Matching explicit CPU-only authorization required')
            if time.time()>=spec['deadline_unix'] or spec['cap_usd']<1:raise PermissionError('CPU stage cap/deadline not bound')
            volume.reload()
            from humanlm_project.research_reuse import archive_A_summary
            try:return archive_A_summary('/workspace/humanlm-cache/research/rq1-public-qh-20261130/v500/H',
                '/workspace/humanlm-cache/research/open-judge-thinking-20261201/gptoss120_medium',
                '/workspace/recipe','/workspace/humanlm-cache/research/rq2-a-reuse-ossm-v1/A')
            finally:volume.commit()
        self.verify=verify
    def start(self):self.context=self.app.run(detach=True);self.context.__enter__()
    def close(self):self.context.__exit__(None,None,None)
