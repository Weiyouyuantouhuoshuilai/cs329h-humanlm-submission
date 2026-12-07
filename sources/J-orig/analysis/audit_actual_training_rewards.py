"""Offline differential of real paidJudgeoutputs against pinnedofficial extraction/score rules."""
import argparse,json,math,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.official_judge import extract,group
p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True);p.add_argument('--limit',type=int,default=1000);a=p.parse_args();run=Path(a.run_dir)
report={'sampled_raw_responses':0,'both_accept_equal_scores':0,'both_reject':0,'documented_id_or_nonfinite_guard_difference':0,'unexpected_differences':[],'no_additional_model_calls':True}
paths=sorted((run/'judge_raw').glob('*.json'),key=lambda x:x.stat().st_mtime)[:a.limit]
for path in paths:
    data=json.loads(path.read_text());response=data.get('response',{})
    if 'choices' not in response:continue
    raw=response['choices'][0]['message'].get('content')
    if not isinstance(raw,str):continue
    match=re.search(r'<\|The Start of Generated [^\n]*\|>\n(\{.*?\})\n<\|The End of Generated',data['prompt'],re.S)
    if not match:continue
    n=len(json.loads(match.group(1)));report['sampled_raw_responses']+=1
    official=ours=None;rejected_official=rejected_ours=False
    try:
        value=extract(raw);value.pop('key_points')
        if not isinstance(value,dict) or len(value)!=n:raise ValueError('Officialcardinality')
        official=[]
        for item in value.values():
            if not isinstance(item,dict) or 'score' not in item or 'thought' not in item:raise ValueError('Officialrequiredfields')
            official.append(min(max(float(item['score']),0.),1.))
    except Exception:rejected_official=True
    try:ours=[x['score'] for x in group(raw,n)]
    except Exception:rejected_ours=True
    if rejected_official and rejected_ours:report['both_reject']+=1
    elif not rejected_official and not rejected_ours and official==ours:report['both_accept_equal_scores']+=1
    else:
        value=extract(raw);value.pop('key_points',None)
        ordered=[str(k) for k in value] if isinstance(value,dict) else []
        if not rejected_official and (ordered!=[str(i) for i in range(1,n+1)] or any(not math.isfinite(x) for x in official)):report['documented_id_or_nonfinite_guard_difference']+=1
        else:report['unexpected_differences'].append({'attempt_file':path.name,'candidate_count':n,'official_rejected':rejected_official,'ours_rejected':rejected_ours})
(run/'actual_training_reward_differential.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
