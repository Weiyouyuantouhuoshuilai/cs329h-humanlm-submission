"""Small adapters for native StateDataset. No trainer or GRPO math replacement."""
import copy
from .io import digest
from .protocol import STATE_CONFIG, STATES

def append_states(system, bundle):
    from .conditioning_prompt import append
    return append(system,bundle)

def cache_identity(*,split,sample_id,input_sha256,predictor,prompt_sha256,decoding,parser):
    if split not in ("train","validation","test"):raise ValueError("Explicit split required")
    return {"split":split,"sample_id":sample_id,"input_sha256":input_sha256,
            "predictor":predictor,"prompt_sha256":prompt_sha256,"decoding":decoding,"parser":parser}

def verified_bundle(record, expected):
    if record["identity"] != expected or record["cache_key"] != digest(expected):
        raise ValueError("Cross-split/model/input/protocol cache reuse")
    append_states("",record["states"])
    if record.get("status") != "ok":raise ValueError("Invalid state bundle")
    return copy.deepcopy(record["states"])

def make_dataset_class(native):
    class ResearchStateDataset(native):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            cfg=self.config.get("research",{})
            active=list(cfg.get("active_tasks",[]))
            if not active or len(set(active))!=len(active) or any(t not in STATE_CONFIG for t in active):
                raise ValueError("Explicit supported active_tasks required")
            if list(self.state_names) != list(STATE_CONFIG):
                raise ValueError("Native full state schema/order must be preserved")
            if not self.augment_with_states or self.truncation != "error":
                raise ValueError("Research dataset requires augmentation and no silent truncation")
            if self.is_train:self.state_names=active
            self.research_conditioned=bool(cfg.get("conditioning",False))
            if self.research_conditioned and active != ["response"]:
                raise ValueError("Conditioned training requires response-only")
        def _get_state_system_prompt(self,row_dict,state_name):
            system=super()._get_state_system_prompt(row_dict,state_name)
            if self.research_conditioned:
                info=row_dict["extra_info"]
                # Prepared rows carry an integrity-checked cache record and expected identity.
                system=append_states(system,verified_bundle(info["research_state_cache"],info["research_state_identity"]))
            return system
    return ResearchStateDataset

def common_eligible(variants, token_count, max_tokens=5120):
    """variants maps condition -> sample_id -> fully rendered actor prompt.

    token_count must be the actual frozen tokenizer with add_special_tokens=False.
    Reject unequal ID sets; never independently drop or silently truncate a group.
    """
    if not variants:raise ValueError("No conditions")
    ids=set(next(iter(variants.values())))
    if any(set(rows)!=ids for rows in variants.values()):raise ValueError("Comparison IDs differ")
    lengths={name:{sid:token_count(prompt) for sid,prompt in rows.items()} for name,rows in variants.items()}
    keep=sorted(sid for sid in ids if all(lengths[n][sid]<=max_tokens for n in variants))
    return {"sample_ids":keep,"excluded_ids":sorted(ids-set(keep)),"lengths":lengths,
            "total":len(ids),"eligible":len(keep),"silent_truncation":False}
