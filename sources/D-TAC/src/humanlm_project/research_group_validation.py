"""Frozen four-candidate Judge diagnostic. Local planning is free; real text stays remote."""
import argparse,hashlib,json,os,random,re,statistics,time,uuid
from pathlib import Path
from .io import digest,read_json,read_jsonl,write_json,append_jsonl
from .judge_profile import frozen_judges,profile_identity
from .protocol import STATE_CONFIG
from .official_judge import group

TASKS=tuple(STATE_CONFIG)

def plan(per_task=8):
    if type(per_task) is not int or not 1<=per_task<=32:raise ValueError('Bounded groups per task required')
    return {'judge_protocol':frozen_judges()['protocol_id'],'judges_sha256':profile_identity(),
        'groups':len(TASKS)*per_task,'groups_per_task':per_task,'candidates_per_group':4,
        'primary_calls':len(TASKS)*per_task,'repeat_calls':len(TASKS)*per_task,
        'permutation_calls':len(TASKS)*per_task,'nominal_calls':len(TASKS)*per_task*3,
        'max_paid_attempts_per_request':3,'new_policy_generations':0,'new_gpu_calls':0,
        'tasks':list(TASKS),'execute':False,'selection':'fixed hash order within task and early/middle/late bins; no reward-based selection'}

def prepare_records(records,per_task=8):
    specification=plan(per_task);chosen=[];seen=set()
    bins=[('early',1,50),('middle',51,175),('late',176,276)]
    for task in TASKS:
        pools={label:[] for label,_,_ in bins}
        for record in records:
            if record.get('task')!=task or len(record.get('candidates',[]))!=4:continue
            texts=[c['text'] for c in record['candidates']]
            if len(set(texts))!=4 or any(not t.strip() for t in texts):continue
            label=next((name for name,lo,hi in bins if isinstance(record.get('step'),int) and lo<=record['step']<=hi),None)
            if label is not None:pools[label].append(record)
        for label in pools:pools[label].sort(key=lambda x:digest({'seed':329,'prompt':x['prompt_hash']}))
        selected=[];position=0
        while len(selected)<per_task:
            advanced=False
            for label,_,_ in bins:
                if position<len(pools[label]):
                    record=pools[label][position];key=record['prompt_hash']
                    if key in seen:continue
                    selected.append(record);seen.add(key);advanced=True
                    if len(selected)==per_task:break
            if not advanced and position>=max(map(len,pools.values())):break
            position+=1
        if len(selected)!=per_task:raise ValueError('Insufficient archived four-distinct nonempty groups for '+task)
        for record in selected:
            if hashlib.sha256(record['prompt'].encode()).hexdigest()!=record['prompt_hash']:raise ValueError('Recorded prompt hash differs')
            match=re.search(r'<\|The Start of Generated (\w+)s\|>\n(\{.*?\})\n<\|The End of Generated',record['prompt'],re.S)
            if not match or match[1]!=task or list(json.loads(match[2]).keys())!=['1','2','3','4'] or list(json.loads(match[2]).values())!=[c['text'] for c in record['candidates']]:
                raise ValueError('Original prompt/candidate order mismatch')
            scores=[float(c['score']) for c in record['candidates']]
            if any(not 0<=v<=1 for v in scores):raise ValueError('Invalid reference reward')
            chosen.append({'group_id':record['prompt_hash'],'task':task,'step':record['step'],
                'prompt':record['prompt'],'candidates':record['candidates'],
                'baseline_model':record.get('baseline_model'),'baseline_provider':record.get('baseline_provider')})
    manifest={**specification,'records_sha256':digest(chosen),'source_scope':'historical valid four-distinct groups; approximate step mapping; excludes duplicates/invalids',
        'training_approved':False}
    return manifest,chosen

def requests_for(manifest,records):
    if digest(records)!=manifest['records_sha256'] or manifest['judges_sha256']!=profile_identity():raise ValueError('Group corpus/profile changed')
    result=[]
    for record in records:
        for mode in ('primary','repeat','permuted'):
            order=list(range(4));prompt=record['prompt']
            if mode=='permuted':
                random.Random(int(record['group_id'][:16],16)).shuffle(order)
                if order==list(range(4)):order=order[1:]+order[:1]
                pattern=r'(<\|The Start of Generated \w+s\|>\n)(\{.*?\})(\n<\|The End of Generated)'
                candidates={i+1:record['candidates'][j]['text'] for i,j in enumerate(order)}
                prompt,count=re.subn(pattern,lambda m:m[1]+json.dumps(candidates,indent=2)+m[3],prompt,flags=re.S)
                if count!=1:raise ValueError('Expected one candidate block')
            identity={'manifest_sha256':digest(manifest),'group_id':record['group_id'],'mode':mode,
                'candidate_order':order,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()}
            result.append({**identity,'request_key':digest(identity),'prompt':prompt})
    return result

def advantages(values):
    sd=statistics.stdev(values);mean=statistics.mean(values)
    return [(v-mean)/(sd+1e-6) for v in values]

def comparison(left,right):
    sign=lambda v:(v>0)-(v<0)
    pairs=[(i,j) for i in range(4) for j in range(i+1,4)]
    untied=[(i,j) for i,j in pairs if left[i]!=left[j] and right[i]!=right[j]]
    return {'mae':sum(abs(a-b) for a,b in zip(left,right))/4,
        'advantage_sign_agreement':sum(sign(a)==sign(b) for a,b in zip(advantages(left),advantages(right)))/4,
        'pairwise_agreement_untied':sum(sign(left[i]-left[j])==sign(right[i]-right[j]) for i,j in untied)/len(untied) if untied else None,
        'untied_pairs':len(untied),'top_set_overlap':bool({i for i,v in enumerate(left) if v==max(left)} & {i for i,v in enumerate(right) if v==max(right)})}

def analyze(manifest,records,rows):
    requests={x['request_key']:x for x in requests_for(manifest,records)};accepted={}
    for row in rows:
        key=row['request_key']
        if key not in requests or key in accepted:raise ValueError('Duplicate/unrequested group score')
        if row.get('status')!='ok' or any(row.get(k)!=v for k,v in requests[key].items() if k!='prompt'):raise ValueError('Group score identity mismatch')
        values=row['scores']
        if len(values)!=4 or any(not isinstance(v,(int,float)) or not 0<=v<=1 for v in values):raise ValueError('Invalid group scores')
        accepted[key]=row
    by_group={r['group_id']:{'task':r['task'],'reference':[c['score'] for c in r['candidates']],
        'words':[len(c['text'].split()) for c in r['candidates']]} for r in records}
    for row in accepted.values():by_group[row['group_id']][row['mode']]=row['scores']
    summary={}
    for task in ('all',*TASKS):
        groups=[x for x in by_group.values() if 'primary' in x and (task=='all' or x['task']==task)]
        item={'primary_groups':len(groups),'zero_variance_groups':sum(len(set(x['primary']))==1 for x in groups)}
        for label,other in [('historical_reference','reference'),('repeat','repeat'),('permutation','permuted')]:
            measured=[comparison(x['primary'],x[other]) for x in groups if other in x]
            item[label]={'groups':len(measured),**{key:statistics.mean([m[key] for m in measured if m[key] is not None]) if any(m[key] is not None for m in measured) else None for key in ('mae','advantage_sign_agreement','pairwise_agreement_untied','top_set_overlap')}}
        longest=[]
        for x in groups:
            indices=[i for i,n in enumerate(x['words']) if n==max(x['words'])]
            a,b=advantages(x['reference']),advantages(x['primary'])
            longest.append(sum(b[i]-a[i] for i in indices)/len(indices))
        item['longest_candidate_advantage_shift_vs_historical']=statistics.mean(longest) if longest else None
        summary[task]=item
    return {'judge_protocol':frozen_judges()['protocol_id'],'accepted_calls':len(accepted),'expected_calls':len(requests),
        'missing_request_keys':sorted(set(requests)-set(accepted)),'tasks':summary,'training_approved':False,
        'interpretation':'Historical Judge agreement is not truth. Evaluate ties/rank/advantage/repeat/permutation before P0; no full-training approval.',
        'reference_model_counts':{str(model):sum(r.get('baseline_model')==model for r in records) for model in {r.get('baseline_model') for r in records}},
        'limitations':['Selected historical four-distinct nonempty groups do not measure invalid/duplicate rollout prevalence.',
            'No new policy outputs or actual optimizer update; P0 must still measure fresh training reward latency and behavior.']}

def execute(project,directory,auth):
    from .research_execution import pod_only,authorize,reserve_stage_fixed_costs
    project=pod_only(project);directory=Path(directory).resolve()
    if not directory.is_relative_to('/workspace'):raise ValueError('Group data and outputs stay remote')
    manifest=read_json(directory/'manifest.json');records=read_jsonl(directory/'groups.jsonl')
    if manifest['judges_sha256']!=profile_identity(project):raise ValueError('Frozen Judge differs')
    authorize(auth,action='group-validation',identity=digest(manifest));reserve_stage_fixed_costs(auth)
    from .credentials import load_project_env
    load_project_env(project,required=('OPENROUTER_API_KEY',))
    os.environ.update(HUMANLM_RUN_DIR=str(directory),HUMANLM_API_LEDGER=auth['ledger_path'],
        HUMANLM_GLOBAL_API_CAP=str(auth['total_cap_usd']),HUMANLM_GLOBAL_API_MAX_REQUESTS=str(auth['max_api_requests']),
        HUMANLM_API_RATE_STATE=auth['rate_state_path'],HUMANLM_EVALUATION_DEADLINE_UNIX=str(auth['deadline_unix']),
        HUMANLM_EVALUATION_RPM=str(auth['evaluation_rpm']),HUMANLM_OFFICIAL_UTILS=str(project/'external/humanlm/humanlm/utils.py'))
    from .training_reward import complete
    import fcntl
    with (directory/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        done={row['request_key']:row for row in read_jsonl(directory/'scores.jsonl')}
        for request in requests_for(manifest,records):
            key=request['request_key']
            if key in done:continue
            attempts=[a for a in read_jsonl(directory/'attempts.jsonl') if a['request_key']==key]
            values=None
            for old in attempts:
                p=directory/'raw'/(old['attempt_id']+'.json')
                if p.exists():
                    try:values=[v['score'] for v in group(read_json(p)['raw'],4)];break
                    except (ValueError,KeyError,TypeError):pass
            for _ in range(max(0,3-len(attempts))) if values is None else []:
                aid=uuid.uuid4().hex;append_jsonl(directory/'attempts.jsonl',{'request_key':key,'attempt_id':aid})
                try:
                    raw=complete(request['prompt'],frozen_judges(project)['training'],'group-validation|'+key)
                    write_json(directory/'raw'/(aid+'.json'),{'raw':raw});values=[v['score'] for v in group(raw,4)];break
                except Exception as exc:
                    if type(exc).__name__ in ('BudgetExceeded','GatewayAccessError'):raise
                    append_jsonl(directory/'errors.jsonl',{'request_key':key,'attempt_id':aid,'error_type':type(exc).__name__})
            if values is None:continue
            restored=[None]*4
            for i,j in enumerate(request['candidate_order']):restored[j]=values[i]
            row={**{k:v for k,v in request.items() if k!='prompt'},'scores':restored,'status':'ok'}
            append_jsonl(directory/'scores.jsonl',row);done[key]=row
            write_json(directory/'summary.json',analyze(manifest,records,list(done.values())))
        result=analyze(manifest,records,list(done.values()));write_json(directory/'summary.json',result);return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['plan','prepare-archive','run','analyze'])
    parser.add_argument('--project',default=str(Path(__file__).resolve().parents[2]));parser.add_argument('--directory')
    parser.add_argument('--per-task',type=int,default=8);parser.add_argument('--authorization');parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if args.command=='plan':result=plan(args.per_task)
    elif args.command=='run' and not args.execute:result={**plan(args.per_task),'required':'remote prepared manifest + exact stage authorization; no API call made'}
    else:
        from .research_execution import pod_only
        project=pod_only(args.project);directory=Path(args.directory).resolve()
        if not directory.is_relative_to('/workspace'):raise ValueError('Payloads remain remote')
        if args.command=='prepare-archive':
            import sys
            sys.path.insert(0,str(project/'research'))
            from archive_readonly import load_archive
            records,provenance,_=load_archive(project/'.env',include_prompts=True)
            manifest,selected=prepare_records(records,args.per_task);manifest['archive_provenance']=provenance
            if directory.exists():raise FileExistsError('Do not overwrite frozen group panel')
            directory.mkdir(parents=True);write_json(directory/'manifest.json',manifest)
            (directory/'groups.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in selected))
            result={'directory':str(directory),'manifest_sha256':digest(manifest),'nominal_calls':manifest['nominal_calls'],'new_calls':0}
        elif args.command=='run':
            if not args.authorization:parser.error('Explicit --authorization required')
            result=execute(project,directory,read_json(args.authorization))
        else:result=analyze(read_json(directory/'manifest.json'),read_jsonl(directory/'groups.jsonl'),read_jsonl(directory/'scores.jsonl'))
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
