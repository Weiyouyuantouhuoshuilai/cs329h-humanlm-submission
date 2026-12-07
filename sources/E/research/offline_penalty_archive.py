"""Replay frozen historical Judge returns in RAM; persist aggregate numbers only."""
import collections,json,sys,time,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.research_penalty import replay_group
os.environ['HUMANLM_OFFICIAL_UTILS']=str(ROOT/'external/humanlm/humanlm/utils.py')
from archive_readonly import load_archive

def main():
    started=time.monotonic()
    records,provenance,attempts=load_archive(ROOT/'.env')
    bins=[('early',1,50),('middle',51,175),('late',176,276)]
    specs=[dict(threshold_words=t,coefficient=c,clip_zero=clip,invalid_policy='native_zero_audit_only')
           for t in (15,30,60) for c in (.01,.03,.05,.10) for clip in (False,True)]
    counters=collections.Counter();aggregates={}
    for record in records:
        task=record['task']
        if task=='response':continue
        if len(record['candidates'])!=4:
            counters['excluded_not_four_unique_candidates']+=1;continue
        candidates=[{'reward':c['score'],'text':c['text'],'valid':bool(c['text'].strip())} for c in record['candidates']]
        if any(not c['valid'] for c in candidates):
            counters['excluded_empty_without_native_validity_mapping']+=1;continue
        step=record['step'];stage=next((n for n,lo,hi in bins if step is not None and lo<=step<=hi),'unmapped')
        counters['eligible_groups']+=1;counters[task]+=1
        words=[len(c['text'].split()) for c in candidates]
        for index,spec in enumerate(specs):
            result=replay_group(candidates,spec)
            for label in ('all',stage):
                key=(task,label,index)
                a=aggregates.setdefault(key,dict(groups=0,zero_variance_groups=0,advantage_sign_changes=0,
                    longest_positive_advantage=0,longest_mean_advantage_sum=0.,raw_longest_positive_advantage=0,raw_longest_mean_advantage_sum=0.,raw_zero_variance_groups=0,negative_candidates=0,
                    invalid_preference_pairs=0,raw_reward_sum=0.,effective_reward_sum=0.,length_words_sum=0))
                a['groups']+=1;a['zero_variance_groups']+=int(result['zero_variance'])
                a['advantage_sign_changes']+=result['advantage_sign_changes']
                longest=[c for c,n in zip(result['candidates'],words) if n==max(words)]
                mean=sum(c['effective_advantage'] for c in longest)/len(longest)
                a['longest_positive_advantage']+=int(mean>0);a['longest_mean_advantage_sum']+=mean
                raw_mean=sum(c['raw_advantage'] for c in longest)/len(longest)
                a['raw_longest_positive_advantage']+=int(raw_mean>0);a['raw_longest_mean_advantage_sum']+=raw_mean
                a['raw_zero_variance_groups']+=int(len({c['reward'] for c in candidates})==1)
                a['negative_candidates']+=sum(c['effective_training_reward']<0 for c in result['candidates'])
                a['invalid_preference_pairs']+=result['invalid_preference_pairs']
                a['raw_reward_sum']+=sum(c['raw_judge_reward'] for c in result['candidates'])
                a['effective_reward_sum']+=sum(c['effective_training_reward'] for c in result['candidates'])
                a['length_words_sum']+=sum(words)
    rows=[]
    for (task,stage,index),a in sorted(aggregates.items()):
        n=a['groups'];rows.append(dict(task=task,stage=stage,spec=specs[index],**a,
            zero_variance_group_rate=a['zero_variance_groups']/n,
            longest_positive_advantage_rate=a['longest_positive_advantage']/n,
            longest_mean_advantage=a['longest_mean_advantage_sum']/n,
            raw_zero_variance_group_rate=a['raw_zero_variance_groups']/n,
            raw_longest_positive_advantage_rate=a['raw_longest_positive_advantage']/n))
    report={'scope':'historical CPU counterfactual; not new training outcomes','provenance':provenance,
        'counts':dict(counters),'variants':rows,'seconds':time.monotonic()-started,
        'judge_calls':0,'model_calls':0,'raw_files_persisted':0,'penalty_selected_for_training':None,
        'limitations':['Only groups with four distinct nonempty Judge candidates are included; deduplicated smaller groups cannot reconstruct original four-candidate mapping.',
            'Retries are deduplicated by inferred step and prompt; step attribution uses archived timestamps, not an exact saved rollout-group identifier.',
            'Invalid-output incentives are tested separately with controlled fixtures; this selected corpus cannot estimate their prevalence.',
            'Shorter output or reduced longest-candidate advantage is not evidence of better semantic state quality.',
            'No coefficient is selected solely by these arithmetic diagnostics.']}
    path=ROOT/'artifacts/offline_penalty_archive_summary.json';path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='variants'},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
