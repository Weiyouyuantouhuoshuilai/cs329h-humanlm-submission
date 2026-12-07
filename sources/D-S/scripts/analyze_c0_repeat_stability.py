"""Compare already accepted B/C0 Judge scores on identical parsed generations."""
import pathlib,json,statistics,hashlib,collections,time
import numpy as np
R=pathlib.Path('/workspace/humanlm-cache/research')
B=R/'jcn-20261203/B500-statev1/B';C=R/'evaluations/C0'
def rows(p): return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
b={(x['sample_id'],x['metric']):x for x in rows(B/'scores.jsonl')}
c={(x['sample_id'],x['metric']):x for x in rows(C/'scores.jsonl')}
samples={x['sample_id']:x for x in json.loads((C/'samples.json').read_text())}
pairs=collections.defaultdict(list);excluded=collections.Counter()
for key,x in b.items():
    if key not in c: excluded['missing_pair']+=1;continue
    y=c[key];a=x['score_identity'];z=y['score_identity']
    if any(a[k]!=z[k] for k in ['parsed_sha256','reference_sha256','request_protocol_hash','judge']):
        excluded['different_generation_or_protocol']+=1;continue
    sid,metric=key
    for dim,v in x['scores'].items():
        pairs[('R' if metric=='response' else 'S/'+dim)].append((sid,v,y['scores'][dim]))
    if metric=='response_states': pairs['S'].append((sid,statistics.mean(x['scores'].values()),statistics.mean(y['scores'].values())))
def paired(rows):
    diffs=np.array([z-y for _,y,z in rows]);users=sorted(set(samples[s]['user_id'] for s,_,_ in rows));idx={u:i for i,u in enumerate(users)}
    counts=np.zeros(len(users));sums=np.zeros(len(users))
    for s,y,z in rows: j=idx[samples[s]['user_id']];counts[j]+=1;sums[j]+=z-y
    draws=np.random.default_rng(329).multinomial(len(users),np.full(len(users),1/len(users)),size=5000)
    boot=(draws@sums)/(draws@counts)
    return {'n':len(rows),'users':len(users),'B_mean':statistics.mean(y for _,y,z in rows),'C0_mean':statistics.mean(z for _,y,z in rows),'C0_minus_B_mean':float(diffs.mean()),'user_cluster_95_ci':np.quantile(boot,[.025,.975]).tolist(),'mean_absolute_score_change':float(np.abs(diffs).mean()),'exact_score_match_rate':float(np.mean(diffs==0))}
out={'created_unix':time.time(),'new_Judge_calls':0,'new_model_calls':0,'comparison':'Only identical parsed output, reference, request protocol and exact Judge config; B vs fresh C0.','limits':['Post-hoc selected subset, not a fresh random validation panel.','One repeated pair cannot establish stable temporal drift or Judge accuracy.','Configuration equality does not prove provider implementation remained identical.'],'excluded_score_jobs':dict(excluded),'metrics':{k:paired(v) for k,v in pairs.items()}}
p=R/'jcn-20261203/analysis/C0_IDENTICAL_OUTPUT_JUDGE_STABILITY.json';p.write_text(json.dumps(out,indent=2))
print(json.dumps({'output':str(p),'metrics':{k:v for k,v in out['metrics'].items() if k in ['R','S']},'new_Judge_calls':0}))