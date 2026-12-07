"""Offline real-rollout signal audit; executes on Pod and makes no API calls."""
import json, collections, pathlib, statistics, time, hashlib
ROOT=pathlib.Path('/workspace/humanlm-cache/research')
RUNS={'J-fix':'research-jfix276-cerebras-20261203-r1','C':'rq2-c-ossm-v1','N':'rq2-n-ossm-v1'}
def rows(p):
    if not p.exists(): return []
    out=[]
    for line in p.read_text().splitlines():
        try: out.append(json.loads(line))
        except json.JSONDecodeError: pass
    return out
out={'created_unix':time.time(),'new_model_calls':0,'new_Judge_calls':0,'runs':{},'limits':['Training rewards are not fixed-panel R/S/D.','Single training seed; no causal Judge attribution.','Original training used GPT-5-mini medium; original evaluation used Haiku. No matched old-Judge group scores are available here.']}
for name,rid in RUNS.items():
    r=ROOT/'runs'/rid
    ts=rows(r/'task_metrics.jsonl'); tr=rows(r/'train_metrics.jsonl')
    invocation=json.loads((r/'active_invocation.json').read_text())
    started=invocation['started_unix']; resume=invocation.get('resume')
    resume_step=int(pathlib.Path(resume).name.rsplit('_',1)[-1]) if resume else None
    # On resume, exclude the uncheckpointed parent tail and retain the new segment.
    retained_times={int(x['global_step']):x['unix_time'] for x in tr if resume_step is None or int(x['global_step'])<=resume_step or x['unix_time']>=started}
    latest_task={}
    for x in ts:
        step=int(x['global_step'])
        # task rows lack timestamps; for duplicated steps the last row is the new segment.
        if step in retained_times: latest_task[(step,x['task'])]=x
    bins=collections.defaultdict(list)
    for (step,task),x in latest_task.items():
        phase='001-025' if step<=25 else '026-050' if step<=50 else '051-075' if step<=75 else '076-125' if step<=125 else '126-175' if step<=175 else '176-225' if step<=225 else '226-276'
        bins[(phase,task)].append(x)
    summary=[]
    for (phase,task),xx in sorted(bins.items()):
        rollouts=sum(x['rollouts'] for x in xx); groups=sum(x['groups'] for x in xx)
        entry={'phase':phase,'task':task,'steps_observed':len(xx),'groups':groups,'rollouts':rollouts}
        for key,weight in [('zero_variance_group_rate','groups'),('mean_group_range','groups'),('positive_advantage_rate','rollouts'),('zero_reward_rate','rollouts'),('effective_reward_mean','rollouts'),('output_tokens_mean','rollouts')]:
            denom=sum(x[weight] for x in xx)
            entry[key]=sum(x[key]*x[weight] for x in xx)/denom if denom else None
        summary.append(entry)
    judges=rows(r/'judge_metrics.jsonl')
    out['runs'][name]={'run_id':rid,'latest_retained_step':max(retained_times,default=0),'resume_from_step':resume_step,'parent_tail_discarded_on_resume':bool(resume),'task_phase_summary':summary,'successful_Judge_calls':len(judges),'Judge_config_fingerprints':dict(collections.Counter(x.get('judge_config_sha256') for x in judges)),'verified_reasoning_calls':sum(x.get('reasoning_evidence',{}).get('verified') is True for x in judges)}
folder=ROOT/'jcn-20261203'/'analysis';folder.mkdir(parents=True,exist_ok=True)
(folder/'training_signal_audit.json').write_text(json.dumps(out,indent=2))
print(json.dumps({'output':str(folder/'training_signal_audit.json'),'runs':{k:v['latest_retained_step'] for k,v in out['runs'].items()},'new_Judge_calls':0}))