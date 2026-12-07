"""Lightweight trainer-owned numeric logs. W&B outage never loses local records."""
import math,os,time
from collections import defaultdict
from pathlib import Path
from .io import append_jsonl
def observe_step(metrics,batch,step):
    out=Path(os.environ["HUMANLM_RUN_DIR"])
    clean={k:float(v) for k,v in metrics.items() if isinstance(v,(int,float)) and math.isfinite(float(v))}
    append_jsonl(out/"train_metrics.jsonl",{"global_step":step,"unix_time":time.time(),"invocation":int(os.environ.get("HUMANLM_EXECUTION_ATTEMPT","0")),"resume_from":os.environ.get("HUMANLM_RESUME_FROM"),"metrics":clean})
    scores=batch.batch.get("token_level_scores");advantages=batch.batch.get("advantages")
    if scores is None:return
    values=scores.detach().float().sum(-1).cpu().tolist()
    groups=defaultdict(list);tasks=defaultdict(list);task_indices=defaultdict(list);exposure_groups={}
    for i,(uid,info) in enumerate(zip(batch.non_tensor_batch["uid"],batch.non_tensor_batch["extra_info"])):
        task=info["state_name"];groups[(str(uid),task)].append(values[i]);tasks[task].append(values[i]);task_indices[task].append(i)
        if info.get('research_sample_id') is not None:exposure_groups[(str(uid),task)]=info['research_sample_id']
    for (uid,task),sid in exposure_groups.items():append_jsonl(out/'exposure_metrics.jsonl',{'global_step':step,'task':task,'sample_id':sid,'group_key':uid,'rollout_count':len(groups[(uid,task)])})
    for task,vs in tasks.items():
        gs=[g for (_,t),g in groups.items() if t==task]
        record={"global_step":step,"task":task,"rollouts":len(vs),"groups":len(gs),
            "effective_reward_mean":sum(vs)/len(vs),"zero_reward_rate":sum(v==0 for v in vs)/len(vs),
            "zero_variance_group_rate":sum(max(g)==min(g) for g in gs)/len(gs),
            "mean_group_range":sum(max(g)-min(g) for g in gs)/len(gs)}
        indices=task_indices[task]
        response_mask=batch.batch.get('response_mask')
        if response_mask is None and batch.batch.get('attention_mask') is not None:
            response_mask=batch.batch['attention_mask'][:,-scores.shape[-1]:]
        if response_mask is not None:
            lengths=response_mask.detach().sum(-1).cpu().tolist();ls=sorted(float(lengths[i]) for i in indices)
            record['output_tokens_mean']=sum(ls)/len(ls);record['output_tokens_p95']=ls[int((len(ls)-1)*.95)]
            if advantages is not None:
                av=(advantages.detach()*response_mask).sum(-1)/response_mask.sum(-1).clamp_min(1)
                av=av.cpu().tolist();vals=[float(av[i]) for i in indices]
                record['advantage_mean']=sum(vals)/len(vals);record['positive_advantage_rate']=sum(v>0 for v in vals)/len(vals)
        append_jsonl(out/"task_metrics.jsonl",record)
        for key,value in record.items():
            if key not in ("global_step","task"):
                metrics[f"task/{task}/{key}"]=value
    if os.environ.get("HUMANLM_MODAL_VOLUME"):
        import modal
        modal.Volume.from_name(os.environ["HUMANLM_MODAL_VOLUME"]).commit()


def check_actor_health(metrics):
    """Reject nonfinite loss/gradient/KL/entropy before publishing a checkpoint."""
    import numbers
    def values(v):
        if isinstance(v,dict):
            for x in v.values():yield from values(x)
        elif isinstance(v,(list,tuple)):
            for x in v:yield from values(x)
        elif hasattr(v,'detach'):
            yield from values(v.detach().float().cpu().tolist())
        elif isinstance(v,numbers.Real):yield float(v)
    for name,value in metrics.items():
        if any(word in name.lower() for word in ('loss','grad_norm','entropy','kl')):
            if any(not math.isfinite(x) for x in values(value)):raise RuntimeError('Nonfinite actor health metric: '+name)
