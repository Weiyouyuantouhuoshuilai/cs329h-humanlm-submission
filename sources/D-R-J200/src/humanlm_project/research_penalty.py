"""Offline-only length intervention; no Judge calls and no new reward defaults."""
import math
import re
import statistics

def validate_penalty(spec):
    if set(spec) != {"threshold_words","coefficient","clip_zero","invalid_policy"}:
        raise ValueError("Penalty must explicitly define all semantics")
    for k in ("threshold_words","coefficient"):
        if isinstance(spec[k],bool) or not isinstance(spec[k],(int,float)) or not math.isfinite(spec[k]):
            raise ValueError("Penalty numbers must be finite")
    if spec["threshold_words"] <= 0 or spec["coefficient"] < 0:
        raise ValueError("Invalid threshold/coefficient")
    if type(spec["clip_zero"]) is not bool or spec["invalid_policy"] not in ("native_zero_audit_only","native_zero"):
        raise ValueError("Invalid-output semantics not selected for training; replay only")

def adjust(raw_reward, state_text, valid, spec):
    validate_penalty(spec)
    if not math.isfinite(raw_reward) or not 0 <= raw_reward <= 1:
        raise ValueError("Expected native finite [0,1] reward")
    if not valid:
        if raw_reward != 0: raise ValueError("Invalid native generation must have native zero reward")
        length, penalty, effective = None, 0., 0.
    else:
        if not isinstance(state_text,str) or not state_text.strip(): raise ValueError("Valid state must be nonempty")
        length=len(re.findall(r"\S+",state_text))
        penalty=spec["coefficient"]*max(0.,(length-spec["threshold_words"])/spec["threshold_words"])
        effective=raw_reward-penalty
        if spec["clip_zero"]: effective=max(0.,effective)
    return {"raw_judge_reward":raw_reward,"length_words":length,"length_penalty":penalty,
            "effective_training_reward":effective,"valid":valid}

def replay_group(candidates, spec):
    if len(candidates) != 4: raise ValueError("Replay requires all four original candidates, including duplicates")
    records=[adjust(c["reward"],c.get("text"),c["valid"],spec) for c in candidates]
    # torch.std uses Bessel correction in the pinned native GRPO kernel.
    def advantages(values):
        sd=statistics.stdev(values); mean=statistics.mean(values)
        return [(v-mean)/(sd+1e-6) for v in values]
    raw=[c["raw_judge_reward"] for c in records]; effective=[c["effective_training_reward"] for c in records]
    old,new=advantages(raw),advantages(effective)
    for row,a,b in zip(records,old,new):row.update(raw_advantage=a,effective_advantage=b)
    invalid_better=sum(not a["valid"] and b["valid"] and a["effective_training_reward"]>b["effective_training_reward"] for a in records for b in records)
    return {"candidates":records,"zero_variance":len(set(effective))==1,
            "invalid_preference_pairs":invalid_better,
            "advantage_sign_changes":sum((a>0)!=(b>0) or (a<0)!=(b<0) for a,b in zip(old,new)),
            "training_approved":False}


def replay_file(path, thresholds=(15,30,60), coefficients=(.01,.03,.05,.10)):
    """Stream prepared full groups; emit aggregate numbers only, never raw text.

    Input JSONL: {"group_id": ..., "candidates": [four {reward,text,valid}]}.
    Deduplicated Judge requests must first be expanded using their original mapping.
    """
    import json
    specs=[{"threshold_words":t,"coefficient":c,"clip_zero":clip,
            "invalid_policy":"native_zero_audit_only"}
           for t in thresholds for c in coefficients for clip in (False,True)]
    totals=[{"spec":spec,"groups":0,"zero_variance_groups":0,
             "groups_with_invalid_preference":0,"advantage_sign_changes":0} for spec in specs]
    count=0
    with open(path,encoding="utf-8",newline="\n") as stream:
        for line in stream:
            if not line.strip():continue
            record=json.loads(line)
            if not record.get("group_id"):raise ValueError("Original group identity required")
            for total in totals:
                result=replay_group(record["candidates"],total["spec"])
                total["groups"]+=1
                total["zero_variance_groups"]+=int(result["zero_variance"])
                total["groups_with_invalid_preference"]+=int(result["invalid_preference_pairs"]>0)
                total["advantage_sign_changes"]+=result["advantage_sign_changes"]
            count+=1
    if not count:raise ValueError("No complete groups")
    return {"groups":count,"variants":totals,"model_calls":0,"judge_calls":0,
            "training_approved":False,"scope":"offline counterfactual; not measured intervention outcomes"}


def validate_training_penalty(spec):
    validate_penalty(spec)
    if spec['invalid_policy']!='native_zero' or spec['clip_zero'] is not True:
        raise ValueError('Training supports explicit native-zero invalid reward with clip-zero only; negative-reward policies remain audit-only')

def apply_native_length_penalty(scores,fields,valid_mask,state_names,keys,step):
    """Native manager hook before terminal reward placement; off unless explicitly set."""
    import os,json
    raw=os.environ.get('HUMANLM_LENGTH_PENALTY_JSON')
    if not raw:return scores
    config=json.loads(raw);spec=config['spec'];validate_training_penalty(spec)
    active=config['tasks']
    if active!=['communication']:raise ValueError('Only P0 communication penalty is currently scoped')
    result=scores.clone();logs=[]
    for i,task in enumerate(state_names):
        if task not in active:continue
        record=adjust(float(scores[i]),fields[i].get(task,''),bool(valid_mask[i]),spec)
        result[i]=record['effective_training_reward']
        group_key=keys[i].item() if hasattr(keys[i],'item') else keys[i]
        logs.append({'task':task,'group_key':group_key,'candidate_position':i,'step':int(step),**record})
    if logs:
        from .io import append_jsonl
        from pathlib import Path
        for record in logs:append_jsonl(Path(os.environ['HUMANLM_RUN_DIR'])/'penalty_metrics.jsonl',record)
    return result
