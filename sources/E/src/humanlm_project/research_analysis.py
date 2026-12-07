"""Paired response alignment with user-cluster uncertainty; no new Judge calls."""
import random,math
from collections import defaultdict

def paired_response_difference(left,right,samples,*,draws=5000,seed=329,extra_confidence_levels=()):
    if type(draws) is not int or draws<100:raise ValueError('At least100 bootstrap draws required')
    if any(isinstance(level,bool) or not isinstance(level,(int,float)) or not math.isfinite(level) or not 0<level<1 for level in extra_confidence_levels):raise ValueError('Finite interval levels in (0,1) required')
    ids={s['sample_id']:s for s in samples}
    if len(ids)!=len(samples):raise ValueError('Duplicate sample metadata')
    def values(rows):
        output={}
        for row in rows:
            if row.get('metric')!='response' or row.get('status')!='ok':continue
            sid=row['sample_id']
            if sid in output or sid not in ids:raise ValueError('Duplicate/unexpected scored sample')
            v=row['scores']['response']
            if not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1:raise ValueError('Invalid score')
            output[sid]=v
        return output
    a,b=values(left),values(right);paired=sorted(set(a)&set(b));groups=defaultdict(list)
    for sid in paired:groups[ids[sid]['user_id']].append(a[sid]-b[sid])
    delta=sum(a[i]-b[i] for i in paired)/len(paired) if paired else None
    units=list(groups.values());boot=[];rng=random.Random(seed)
    if len(units)>1:
        for _ in range(draws):
            chosen=rng.choices(units,k=len(units));boot.append(sum(sum(v) for v in chosen)/sum(map(len,chosen)))
    boot.sort()
    def q(p):
        pos=(len(boot)-1)*p;lo=math.floor(pos);hi=math.ceil(pos);return boot[lo]+(boot[hi]-boot[lo])*(pos-lo)
    result={'difference_left_minus_right':delta,'paired_n':len(paired),'users':len(units),
            'user_cluster_95_ci':[q(.025),q(.975)] if boot else None,'seed':seed,'draws':draws,
            'expected_n':len(ids),'left_missing':len(ids)-len(a),'right_missing':len(ids)-len(b),
            'training_seed_uncertainty_measured':False}
    if extra_confidence_levels:
        result['extra_cluster_percentile_intervals']={str(level):[q((1-level)/2),q(1-(1-level)/2)] if boot else None for level in extra_confidence_levels}
    return result
