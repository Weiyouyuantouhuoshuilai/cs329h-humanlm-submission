"""B-only evaluation coordinator: existing Volume assets, one existing GPU worker."""
class BEndpointBackend:
    def __init__(self,root,values):
        import modal
        from infra.research_modal_backend import ModalBackend
        self.base=ModalBackend(root,'cs329h-humanlm-training',app_name='cs329h-B500-statev1')
        self.app=self.base.app;volume=self.base.volume;image=self.base.image
        @self.app.function(image=image,cpu=2,memory=8192,timeout=900,retries=0,max_containers=1,
            scaledown_window=5,volumes={'/workspace/humanlm-cache':volume},serialized=True)
        def prepare(spec):
            from humanlm_project.research_b_endpoint import prepare as work
            volume.reload()
            try:return work(spec,'/workspace/recipe')
            finally:volume.commit()
        @self.app.function(image=image,cpu=2,memory=8192,timeout=9000,retries=0,max_containers=1,
            scaledown_window=5,volumes={'/workspace/humanlm-cache':volume},
            secrets=[modal.Secret.from_dict({'OPENROUTER_API_KEY':values['OPENROUTER_API_KEY']})],serialized=True)
        def score(spec):
            from humanlm_project.research_b_endpoint import score as work
            volume.reload()
            try:return work(spec,'/workspace/recipe')
            finally:volume.commit()
        self.prepare=prepare;self.score=score;self.generate=self.base.fn
    def start(self):self.base.start()
    def close(self):self.base.close()
