"""Paired fixed500 comparison; no model calls, test reads, or training changes."""
import argparse,csv,json,math,sys,random,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.io import digest
METRICS=['overall','belief','goal','value','stance','emotion','communication']
def load_panel(folder):
    manifest=json.loads((folder/'manifest.json').read_text())
    protocol=json.loads((ROOT/'configs/runpod/evaluation.protocol.json').read_text())
    samples=json.loads((ROOT/'data/validation_panel_500.json').read_text())
    expected={x['sample_id'] for x in samples}
    if set(manifest['sample_ids'])!=expected or manifest['sample_count']!=500:raise RuntimeError('Panel identities differ')
    if manifest['decoding']!=protocol['decoding'] or manifest['judge_sha256']!=digest(protocol['judge']):raise RuntimeError('Scoring/decoding protocol differs')
    rows={x['sample_id']:x for x in csv.DictReader((folder/'scores.anthropic.csv').open())}
    if set(rows)!=expected:raise RuntimeError('CSV sample IDs differ')
    for row in rows.values():
        for metric in METRICS:
            value=float(row[metric]) if row[metric] else None
            if value is not None and not math.isfinite(value):raise RuntimeError('Nonfinite score')
            row[metric]=value
    return rows

def cluster_interval(pairs,field,seed=329,repeats=2000):
    groups={}
    for row in pairs:
        total,n=groups.get(row[field],(0.,0));groups[row[field]]=(total+row['difference'],n+1)
    a=list(groups.values());rng=random.Random(seed);boot=[]
    for _ in range(repeats):
        selected=rng.choices(a,k=len(a))
        boot.append(sum(x[0] for x in selected)/sum(x[1] for x in selected))
    boot.sort()
    def percentile(q):
        h=(len(boot)-1)*q;lo=math.floor(h);hi=math.ceil(h)
        return boot[lo]+(h-lo)*(boot[hi]-boot[lo])
    return {'clusters':len(a),'ci95':[percentile(.025),percentile(.975)]}

def compare(current,reference):
    result={}
    for metric in METRICS:
        pairs=[]
        for sid,row in current.items():
            prior=reference[sid]
            if row[metric] is None or prior[metric] is None:continue
            if row['user_id']!=prior['user_id'] or row['post_id']!=prior['post_id']:raise RuntimeError('Cluster identity mismatch')
            pairs.append({'user_id':row['user_id'],'post_id':row['post_id'],'current':row[metric],'reference':prior[metric],'difference':row[metric]-prior[metric]})
        if not pairs:result[metric]={'paired_count':0};continue
        result[metric]={'paired_count':len(pairs),'current_all_available_mean':float(statistics.mean([r[metric] for r in current.values() if r[metric] is not None])),'reference_all_available_mean':float(statistics.mean([r[metric] for r in reference.values() if r[metric] is not None])),'paired_current_mean':float(statistics.mean([x['current'] for x in pairs])),'paired_reference_mean':float(statistics.mean([x['reference'] for x in pairs])),'paired_difference':float(statistics.mean([x['difference'] for x in pairs])),'primary_user_cluster_bootstrap':cluster_interval(pairs,'user_id'),'thread_cluster_sensitivity':cluster_interval(pairs,'post_id')}
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--target',required=True);args=p.parse_args()
    if args.target not in [f'checkpoint_{n}' for n in [25,75,125,175,200,225,276]]:raise ValueError('Only frozen validation targets')
    current=load_panel(ROOT/'artifacts/runpod-bootstrap/evaluations'/args.target)
    output={'target':args.target,'scope':'Same500 sample IDs, decoding, Judge and paired available scores. No missing scores converted to zero.','uncertainty':'2000 bootstrap resamples of users; thread clustering is a sensitivity check. Conditional sample uncertainty only; does not measure across-seed or repeated-Judge variance.','references':{}}
    for name in ['base_step0','released_anchor']:
        reference=load_panel(ROOT/'artifacts/opinion-joint-eight-bootstrap/evaluations'/name)
        output['references'][name]=compare(current,reference)
    path=ROOT/'analysis/output/runpod'/(args.target+'_paired_comparison.json');path.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({'target':args.target,'overall':{k:v['overall'] for k,v in output['references'].items()},'artifact':str(path)}))
