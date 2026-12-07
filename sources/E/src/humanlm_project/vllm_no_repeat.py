"""vLLM V1 engine-loaded adapter; validation4-gram only, training inactive."""
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor
from .ngram import banned_next_tokens
class RequestNoRepeat:
    def __init__(self,n):self.n=n;self.logged=False
    def __call__(self,prompt_ids,output_ids,scores):
        banned=banned_next_tokens(list(prompt_ids or [])+list(output_ids),self.n)
        if banned:scores[list(banned)]=-float("inf")
        if not self.logged:
            import os
            from pathlib import Path
            from .io import append_jsonl
            if os.environ.get("HUMANLM_RUN_DIR"):
                append_jsonl(Path(os.environ["HUMANLM_RUN_DIR"])/"no_repeat_runtime.jsonl",{"event":"v1_processor_applied","ngram":self.n,"prompt_tokens":len(prompt_ids or []),"output_tokens":len(output_ids),"initial_banned_count":len(banned)})
            self.logged=True
        return scores
class HumanLMNoRepeat(AdapterLogitsProcessor):
    def is_argmax_invariant(self):return False
    @classmethod
    def validate_params(cls,params):
        n=(params.extra_args or {}).get("humanlm_no_repeat_ngram_size",0)
        if n not in (0,4):raise ValueError("HumanLM evaluation requires4-gram; training0")
    def new_req_logits_processor(self,params):
        self.validate_params(params)
        n=(params.extra_args or {}).get("humanlm_no_repeat_ngram_size",0)
        return RequestNoRepeat(n) if n else None
