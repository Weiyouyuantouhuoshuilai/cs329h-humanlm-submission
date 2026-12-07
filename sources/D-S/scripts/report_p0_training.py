"""Read-only P0 training analysis. Run on Pod; no network/model/Judge calls.
Full-rollout token metrics and unique valid graded-candidate word metrics are distinct.
"""
import argparse,bisect,csv,hashlib,json,math,os,re,statistics
from pathlib import Path
from collections import defaultdict

def read_rows(path):
    if not path.exists():return []
    lines=path.read_text().splitlines();out=[]
    for i,line in enumerate(lines):
        if not line.strip():continue
        try:out.append(json.loads(line))
        except ValueError:
            if i!=len(lines)-1:raise
    return out

def mean(a):return statistics.mean(a) if a else None

def quantile(a,p):
    if not a:return None
    a=sorted(a);x=(len(a)-1)*p;l=int(x);h=math.ceil(x)
    return a[l]+(a[h]-a[l])*(x-l)

def correlation(a,b):
    if len(a)<3:return None
    ma=mean(a);mb=mean(b);den=math.sqrt(sum((v-ma)**2 for v in a)*sum((v-mb)**2 for v in b))
    return sum((x-ma)*(y-mb) for x,y in zip(a,b))/den if den else None

def save_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def analyze(run,out,label):
    from humanlm_project.official_judge import group
    lineage_path=run/'continuation_lineage.json'
    lineage=json.loads(lineage_path.read_text()) if lineage_path.exists() else None
    segments=[(Path(lineage['parent_directory']),lineage['parent_through_step']),(run,None)] if lineage else [(run,None)]
    def history(name,key='global_step'):
        return [r for directory,cutoff in segments for r in read_rows(directory/name) if cutoff is None or r.get(key,0)<=cutoff]
    tr={r['global_step']:r for r in history('train_metrics.jsonl')}
    tasks={r['global_step']:r for r in history('task_metrics.jsonl')}
    steps=sorted(set(tr)&set(tasks));table=[];pen=history('penalty_metrics.jsonl','step');pb=defaultdict(list)
    for r in pen:
        if r['step'] in steps:pb[r['step']].append(r)
    formula_bad=0;reward_bad=0
    for step in steps:
        t=tasks[step];m=tr[step]['metrics'];row={'step':step,'rollouts':t['rollouts'],'groups':t['groups'],'effective_reward':t['effective_reward_mean'],'raw_reward':t['effective_reward_mean'] if label=='native' else None,'tokens_mean':t['output_tokens_mean'],'tokens_p95':t['output_tokens_p95'],'clip_ratio':m.get('response_length/clip_ratio'),'zero_reward_rate':t['zero_reward_rate'],'tied_group_rate':t['zero_variance_group_rate'],'pg_loss':m.get('actor/pg_loss'),'kl_loss':m.get('actor/kl_loss'),'grad_norm':m.get('actor/grad_norm'),'entropy':m.get('actor/entropy'),'step_s':m.get('timing_s/step'),'gen_judge_s':m.get('timing_s/gen'),'save_s':m.get('timing_s/save_checkpoint',0),'penalty_active_rollouts':None,'penalty_reduced_reward_rollouts':None,'invalid_rollouts':None,'penalty_word_mean_valid':None}
        if pb[step]:
            b=pb[step];row.update(raw_reward=mean([x['raw_judge_reward'] for x in b]),penalty_active_rollouts=sum(x['length_penalty']>0 for x in b),penalty_reduced_reward_rollouts=sum(x['raw_judge_reward']>x['effective_training_reward'] for x in b),invalid_rollouts=sum(not x['valid'] for x in b),penalty_word_mean_valid=mean([x['length_words'] for x in b if x['valid']]))
            reward_bad+=abs(mean([x['effective_training_reward'] for x in b])-row['effective_reward'])>1e-7
            for x in b:
                exp=max(0,x['raw_judge_reward']-.03*max(0,(x['length_words']-30)/30)) if x['valid'] else 0
                formula_bad+=abs(exp-x['effective_training_reward'])>1e-7
        table.append(row)
    times=[tr[s]['unix_time'] for s in steps];accepted={r['attempt_id']:r for directory,_ in segments for r in read_rows(directory/'judge_metrics.jsonl')};unique={};parse_errors=0
    raw_files=[];discarded_raw=0
    for directory,cutoff in segments:
        boundary=tr[cutoff]['unix_time'] if cutoff is not None and cutoff in tr else float('inf')
        for f in (directory/'judge_raw').glob('*.json'):
            if f.stat().st_mtime<=boundary:raw_files.append(f)
            else:discarded_raw+=1
    for f in raw_files:
        if f.stem not in accepted or not steps:continue
        idx=bisect.bisect_left(times,f.stat().st_mtime)
        if idx>=len(steps):continue
        d=json.loads(f.read_text());match=re.search(r'<\|The Start of Generated [^\n]+\|>\n(.*?)\n<\|The End of Generated',d['prompt'],re.S)
        if not match:parse_errors+=1;continue
        candidates=json.loads(match[1]);response=d['response'];choice=response.get('choices',[{}])[0]
        try:scores=group(choice['message']['content'],len(candidates))
        except Exception:parse_errors+=1;continue
        key=(steps[idx],hashlib.sha256(d['prompt'].encode()).hexdigest())
        # Latest valid retry per identical prompt within a logged step.
        if key in unique and unique[key][0]>f.stat().st_mtime:continue
        unique[key]=(f.stat().st_mtime,[{'step':steps[idx],'prompt_sha256':key[1],'candidate':i+1,'words':len(re.findall(r'\S+',candidates[str(i+1)])),'raw_score':s['score']} for i,s in enumerate(scores)])
    graded=[r for _,rows in unique.values() for r in rows];save_csv(out/(label+'-steps.csv'),table);save_csv(out/(label+'-unique-graded-candidates.csv'),graded)
    valid=[x for x in pen if x['step'] in steps and x['valid']];lat=[accepted[x]['latency_seconds'] for x in accepted];full_rollouts=sum(r['rollouts'] for r in table)
    windows={}
    for name,subset in [('first10',table[:10]),('last10',table[-10:])]:
        windows[name]={'steps':[x['step'] for x in subset],'tokens_mean':mean([x['tokens_mean'] for x in subset]),'effective_reward_mean':mean([x['effective_reward'] for x in subset]),'raw_reward_mean':mean([x['raw_reward'] for x in subset if x['raw_reward'] is not None]),'clip_rate':mean([x['clip_ratio'] for x in subset])}
    summary={'run_id':run.name,'completed_steps':len(steps),'step_numbers':steps,'contiguous_steps':steps==list(range(1,len(steps)+1)),'full_rollouts':full_rollouts,'all_batches_32groups_128rollouts':all(x['groups']==32 and x['rollouts']==128 for x in table),'effective_reward_mean':mean([x['effective_reward'] for x in table]),'tokens_mean_all_rollouts':mean([x['tokens_mean'] for x in table]),'truncated_rollouts':round(sum(x['clip_ratio']*x['rollouts'] for x in table)),'step_time_median_s':quantile([x['step_s'] for x in table],.5),'step_time_mean_s':mean([x['step_s'] for x in table]),'gen_judge_time_median_s':quantile([x['gen_judge_s'] for x in table],.5),'checkpoint_time_total_s':sum(x['save_s'] for x in table),'judge_success_records':len(accepted),'judge_rejections':sum(len(read_rows(directory/'judge_rejections.jsonl')) for directory,_ in segments),'judge_latency_median_s':quantile(lat,.5),'judge_latency_p95_s':quantile(lat,.95),'api_usd_with_buffer':sum(x['ledger_usd'] for x in accepted.values()),'windows':windows,'graded_candidate_words':{'denominator':'unique valid accepted Judge candidates; excludes invalid generations and removes identical prompt retries within step; not all128 rollouts','n':len(graded),'mean':mean([x['words'] for x in graded]),'median':quantile([x['words'] for x in graded],.5),'p95':quantile([x['words'] for x in graded],.95),'over15_rate':mean([x['words']>15 for x in graded]),'over30_rate':mean([x['words']>30 for x in graded]),'word_score_correlation_descriptive':correlation([x['words'] for x in graded],[x['raw_score'] for x in graded]),'replay_parse_errors':parse_errors,'step_attribution':'raw atomic file mtime bounded by subsequent train_metrics unix_time'},'penalty':{'logged_rollouts':sum(len(pb[s]) for s in steps),'formula_mismatches':formula_bad,'training_reward_mean_mismatches':reward_bad,'actually_reduced_reward_rollouts':sum((x['penalty_reduced_reward_rollouts'] or 0) for x in table),'invalid_native_zero_rollouts':sum((x['invalid_rollouts'] or 0) for x in table) if label=='penalty' else None,'valid_word_mean':mean([x['length_words'] for x in valid])},'latest_checkpoint':int((run/'latest_checkpointed_iteration.txt').read_text()) if (run/'latest_checkpointed_iteration.txt').exists() else None,'continuation_parent':lineage['parent_run'] if lineage else None,'common_protocol_transition_after_step':22 if lineage else None,'discarded_parent_raw_requests':discarded_raw,'api_cost_includes_discarded_parent_requests':bool(lineage),'source_sha256':{n:hashlib.sha256((run/n).read_bytes()).hexdigest() for n in ['active_invocation.json','train_metrics.jsonl','task_metrics.jsonl','judge_metrics.jsonl'] if (run/n).exists()}}
    if label=='penalty':
        groups=defaultdict(list)
        for x in pen:
            if x['step'] in steps:groups[(x['step'],str(x['group_key']))].append(x)
        effect={'groups':len(groups),'nonfour_groups':0,'raw_tied_groups':0,'effective_tied_groups':0,'centered_reward_sign_changes':0,'long_valid_rollouts':0,'long_raw_positive_centered':0,'long_effective_positive_centered':0,'long_positive_to_nonpositive':0}
        sign=lambda v:1 if v>1e-7 else (-1 if v< -1e-7 else 0)
        for rows in groups.values():
            if len(rows)!=4:effect['nonfour_groups']+=1;continue
            raw=[x['raw_judge_reward'] for x in rows];eff=[x['effective_training_reward'] for x in rows];mr=mean(raw);me=mean(eff)
            effect['raw_tied_groups']+=max(raw)-min(raw)<1e-7;effect['effective_tied_groups']+=max(eff)-min(eff)<1e-7
            for x,a,b in zip(rows,raw,eff):
                sa,sb=sign(a-mr),sign(b-me);effect['centered_reward_sign_changes']+=sa!=sb
                if x['valid'] and x['length_words']>30:
                    effect['long_valid_rollouts']+=1;effect['long_raw_positive_centered']+=sa>0;effect['long_effective_positive_centered']+=sb>0;effect['long_positive_to_nonpositive']+=sa>0 and sb<=0
        effect['interpretation']='Centered score sign corresponds to GRPO advantage sign away from floating-point ties; not a new backward-pass experiment.'
        summary['penalty']['within_group_effect']=effect
    return summary,table

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='/workspace/humanlm-cache/research/analysis/p0-cerebras60');ap.add_argument('--partial',action='store_true');args=ap.parse_args()
    if not Path('/workspace/p0-control/cerebras-trainers.json').exists():raise RuntimeError('Analyze on Pod; do not copy payloads locally')
    os.environ.setdefault('HUMANLM_OFFICIAL_UTILS','/workspace/cs329h-research/runtime/recipe/humanlm/utils.py')
    control_path=Path('/workspace/p0-control/cerebras-json-trainers.json');control_path=control_path if control_path.exists() else Path('/workspace/p0-control/cerebras-trainers.json');control=json.loads(control_path.read_text());out=Path(args.out).resolve()
    if not out.is_relative_to('/workspace'):raise RuntimeError('Analysis outputs must remain on Pod')
    out.mkdir(parents=True,exist_ok=True);summary={'scope':'P0 communication-only; training diagnostics, not fixed-panel or human quality evaluation','analysis_kind':'partial' if args.partial else 'final','runs':{},'model_calls':0,'judge_calls':0};tables={}
    for x in control['runs']:
        summary['runs'][x['label']],tables[x['label']]=analyze(Path('/workspace/humanlm-cache/research/runs')/x['run_id'],out,x['label'])
    if not args.partial and any(x['completed_steps']!=60 or x['latest_checkpoint']!=60 for x in summary['runs'].values()):raise RuntimeError('Final report requires both60 complete updates and saved checkpoint60')
    try:
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,3,figsize=(15,8))
        for label,rows in tables.items():
            for ax,key,title in zip(axes.flat,['tokens_mean','tokens_p95','effective_reward','kl_loss','step_s','gen_judge_s'],['Mean output tokens /128 rollouts','Per-step P95 output tokens','Effective training reward','KL loss vs fixed reference','Step wall seconds (includes saves)','Generation + Judge wall seconds']):
                ax.plot([x['step'] for x in rows],[x[key] for x in rows],label=label);ax.set_title(title);ax.set_xlabel('GRPO step');ax.grid(alpha=.25)
        
        if any(x.get('common_protocol_transition_after_step') for x in summary['runs'].values()):
            for ax in axes.flat:ax.axvline(22.5,color='gray',linestyle=':',alpha=.7)
        fig.suptitle('P0: same Q initialization; strict Judge JSON from step23 (dotted line)')
        axes.flat[0].legend();fig.tight_layout();fig.savefig(out/'training_curves.png',dpi=150);plt.close(fig);summary['plot']='training_curves.png'
    except ImportError:summary['plot']=None
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    lines=['# P0 Cerebras native / penalty training diagnostics','',summary['scope'],'','|Metric|native|penalty|','|---|---:|---:|']
    for k in ['completed_steps','full_rollouts','tokens_mean_all_rollouts','truncated_rollouts','effective_reward_mean','step_time_mean_s','gen_judge_time_median_s','checkpoint_time_total_s','judge_latency_median_s','judge_latency_p95_s','api_usd_with_buffer']:
        vals=[summary['runs'][label][k] for label in ['native','penalty']];lines.append('|'+k+'|'+'|'.join(f'{v:.6g}' if isinstance(v,float) else str(v) for v in vals)+'|')
    lines += ['','## Interpretation limits','','One training seed per condition. Training batches change over time; rewards are not held-out alignment. Judge and precision match across these two runs, but differ from archived Crusoe/DeepInfra experiments. Do not infer that a flat or falling PPO loss demonstrates better human alignment.','', 'All-rollout token lengths and truncations include invalid outputs. Candidate word statistics are conditional on unique valid graded candidates and must not be described as the full rollout distribution. Native invalid counts are not available from these length summaries; penalty validity is explicitly logged.','', 'For resumed runs, both conditions use original text JSON through22 and strict official-field JSON from23; parent work after22 is excluded from trajectory but its API cost remains included. Raw model/Judge outputs, step CSVs, source hashes and plots remain on Pod. This report uses no new generation or Judge call.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='runs'}));print(json.dumps(summary['runs']))

if __name__=='__main__':main()
