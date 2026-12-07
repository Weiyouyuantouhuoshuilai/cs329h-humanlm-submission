"""Paired public-model endpoint analysis. No model/Judge/network calls."""
import math,statistics
from .protocol import STATES
from .research_analysis import paired_response_difference

def score_vectors(rows,samples):
    allowed={s['sample_id'] for s in samples};seen=set();by={sid:{} for sid in allowed}
    for row in rows:
        sid=row['sample_id'];metric=row['metric'];key=(sid,metric)
        if sid not in allowed or key in seen:raise ValueError('Duplicate/unexpected endpoint score')
        seen.add(key)
        if row.get('status')!='ok':continue
        for name,value in row['scores'].items():
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:raise ValueError('Invalid alignment score')
            label='R' if metric=='response' and name=='response' else 'S_'+name if metric=='response_states' and name in STATES else 'D_'+name if metric=='direct_'+name and name in STATES else None
            if label is None:raise ValueError('Unexpected metric/score dimension')
            by[sid][label]=value
    for values in by.values():
        for prefix in ('S','D'):
            if all(prefix+'_'+state in values for state in STATES):values[prefix+'_mean']=statistics.mean(values[prefix+'_'+state] for state in STATES)
    return by

def correlation(pairs):
    if len(pairs)<3:return {'n':len(pairs),'pearson':None,'spearman':None}
    a,b=zip(*pairs);ma=statistics.mean(a);mb=statistics.mean(b)
    num=sum((x-ma)*(y-mb) for x,y in pairs);den=math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))
    def ranks(values):
        order=sorted(range(len(values)),key=lambda i:values[i]);output=[0.]*len(values);start=0
        while start<len(order):
            end=start+1
            while end<len(order) and values[order[end]]==values[order[start]]:end+=1
            for i in order[start:end]:output[i]=(start+1+end)/2
            start=end
        return output
    ra,rb=ranks(a),ranks(b);mid=(len(pairs)+1)/2
    rank_den=math.sqrt(sum((x-mid)**2 for x in ra)*sum((y-mid)**2 for y in rb))
    return {'n':len(pairs),'pearson':num/den if den else None,'spearman':sum((x-mid)*(y-mid) for x,y in zip(ra,rb))/rank_den if rank_den else None}

def endpoint_comparison(q_rows,h_rows,samples,*,draws=5000):
    q=score_vectors(q_rows,samples);h=score_vectors(h_rows,samples)
    names=['R','S_mean','D_mean']+['S_'+s for s in STATES]+['D_'+s for s in STATES]
    output={'sample_count':len(samples),'users':len({s['user_id'] for s in samples}),'difference_direction':'H_minus_Q','metrics':{},'associations':{},'inference_scope':'two public endpoints; no training trajectory or causal evidence','multiplicity':'Intervals are marginal exploratory intervals, not familywise significance declarations'}
    for name in names:
        def as_response(table):return [{'sample_id':sid,'metric':'response','status':'ok','scores':{'response':v[name]}} for sid,v in table.items() if name in v]
        result=paired_response_difference(as_response(h),as_response(q),samples,draws=draws)
        ids=[sid for sid in q if name in q[sid] and name in h[sid]]
        result['Q_paired_mean']=statistics.mean(q[sid][name] for sid in ids) if ids else None
        result['H_paired_mean']=statistics.mean(h[sid][name] for sid in ids) if ids else None
        result['Q_all_mean']=statistics.mean(v[name] for v in q.values() if name in v) if any(name in v for v in q.values()) else None
        result['H_all_mean']=statistics.mean(v[name] for v in h.values() if name in v) if any(name in v for v in h.values()) else None
        if all(s.get('post_id') for s in samples):
            contexts=[{**s,'user_id':s['post_id']} for s in samples]
            sensitivity=paired_response_difference(as_response(h),as_response(q),contexts,draws=draws)
            result['post_cluster_95_ci']=sensitivity['user_cluster_95_ci'];result['posts']=sensitivity['users']
        output['metrics'][name]=result
    for name in ('S_mean','D_mean'):
        for model,table in [('Q',q),('H',h)]:output['associations'][model+'_R_vs_'+name]=correlation([(v['R'],v[name]) for v in table.values() if 'R' in v and name in v])
        output['associations']['deltaR_vs_delta'+name]=correlation([(h[sid]['R']-q[sid]['R'],h[sid][name]-q[sid][name]) for sid in q if all(k in q[sid] and k in h[sid] for k in ('R',name))])
    output['dimension_associations']={}
    for state in STATES:
        block={}
        for model,table in [('Q',q),('H',h)]:
            for a,b in [('D_'+state,'S_'+state),('D_'+state,'R'),('S_'+state,'R')]:
                block[model+'_'+a+'_vs_'+b]=correlation([(v[a],v[b]) for v in table.values() if a in v and b in v])
        for a,b in [('D_'+state,'S_'+state),('D_'+state,'R'),('S_'+state,'R')]:
            block['delta_'+a+'_vs_'+b]=correlation([(h[sid][a]-q[sid][a],h[sid][b]-q[sid][b]) for sid in q if all(k in q[sid] and k in h[sid] for k in (a,b))])
        output['dimension_associations'][state]=block
    output['analysis_revision']='rq1-endpoint-dimension-diagnostics-v1'
    return output

def output_diagnostics(rows,expected_count):
    result={}
    for task in ('response',*STATES):
        selected=[g for g in rows if g['task']==task];valid=[g for g in selected if g.get('status')=='generated']
        lengths=[len((g.get('parsed',{}).get('value') or '').split()) for g in valid]
        result[task]={'requested':expected_count,'records':len(selected),'generated':len(valid),'missing':expected_count-len(valid),
            'mean_words':statistics.mean(lengths) if lengths else None,'median_words':statistics.median(lengths) if lengths else None,
            'over15_fraction':sum(n>15 for n in lengths)/len(lengths) if lengths else None,'empty':sum(n==0 for n in lengths),
            'length_finish':sum(g.get('finish_reason')=='length' for g in valid),'mean_output_tokens':statistics.mean(g['output_tokens'] for g in valid) if valid else None,
            'strict_valid':sum(g.get('parsed',{}).get('strict_format_valid') is True for g in valid) if task!='response' else None,
            'fallback_used':sum(g.get('parsed',{}).get('validation_fallback_used') is True for g in valid) if task!='response' else None}
    return result


def gpu_diagnostics(text):
    """Tolerate an incomplete tail while nvidia-smi appends or is terminated."""
    import csv,io
    rows=[];ignored=0
    for row in csv.reader(io.StringIO(text)):
        try:
            if len(row)!=8:raise ValueError('Incomplete telemetry row')
            util=float(row[2]);memory=float(row[4])
            if not math.isfinite(util) or not math.isfinite(memory):raise ValueError('Invalid telemetry')
            rows.append((util,memory))
        except (ValueError,IndexError):ignored+=1
    return {'gpu_samples':len(rows),'ignored_partial_or_invalid_rows':ignored,'observed_gpu_seconds':len(rows)*5,
        'peak_gpu_utilization':max(u for u,m in rows) if rows else None,'peak_memory_mib':max(m for u,m in rows) if rows else None,
        'mean_gpu_utilization_including_startup':statistics.mean(u for u,m in rows) if rows else None}
