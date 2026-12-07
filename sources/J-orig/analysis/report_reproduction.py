"""Render existing authorized results on Pod. No model calls or test-data reads."""
import csv,json,textwrap,unicodedata
from datetime import datetime,timezone
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'analysis/output/runpod';OUT.mkdir(parents=True,exist_ok=True)
EVAL=ROOT/'artifacts/runpod-bootstrap/evaluations'
REF=ROOT/'artifacts/opinion-joint-eight-bootstrap/evaluations'
STATES=['stance','emotion','belief','value','goal','communication']
STEPS=[25,75,125,175,200,225,276]
def read(p):return json.loads(p.read_text())
def panel(p):return read(p/'summary.anthropic.json')
def mean(s,k):return s['metrics'][k]['mean']
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=150,bbox_inches='tight')
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)
def render():
    current={n:panel(EVAL/f'checkpoint_{n}') for n in STEPS if (EVAL/f'checkpoint_{n}/summary.anthropic.json').exists()}
    base=panel(REF/'base_step0');anchor=panel(REF/'released_anchor');ref=read(OUT/'reference_targets.json')
    rows=[]
    for label,s in [('base0',base),*[(f'own{n}',s) for n,s in current.items()],('released175',anchor)]:
        row={'model':label,'sample_count':s['sample_count']}
        for k in ['overall',*STATES]:
            row[k]=mean(s,k);row[k+'_n']=s['metrics'][k]['count']
        rows.append(row)
    with (OUT/'validation_trajectory.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    xs=[0,*current];ys=[mean(base,'overall'),*[mean(s,'overall') for s in current.values()]]
    axes[0].plot(xs,ys,'o-',color='#176b87',label='Our single training trajectory')
    axes[0].axhline(mean(anchor,'overall'),ls='--',color='#ad7025',label='Released author STEP175, same500')
    for x,y in zip(xs,ys):axes[0].annotate(f'{y:.5f}',(x,y),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
    axes[0].set(title='Our frozen500 validation panel',ylabel='Overall alignment')
    points={int(k):v for k,v in ref['blog_response_annotated_points'].items()}
    axes[1].plot(list(points),list(points.values()),'o--',color='#8062a8',label='Published Blog annotations')
    for x,y in points.items():axes[1].annotate(f'{y:.3f}',(x,y),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
    axes[1].set_title('Published Blog: a different original500 panel')
    for ax in axes:
        ax.set_xlabel('Training step');ax.set_ylim(.17,.28);ax.grid(alpha=.2);ax.legend(fontsize=8,loc='lower right')
    fig.suptitle('Figure1 comparison: observed checkpoints only; lines connect measured means')
    fig.tight_layout();save(fig,'figure1_alignment_trajectory')
    fig,axes=plt.subplots(2,3,figsize=(12,7.3))
    for k,ax in zip(STATES,axes.flat):
        yy=[mean(base,k),*[mean(s,k) for s in current.values()]]
        ax.plot(xs,yy,'o-',color='#176b87',label='Our trajectory')
        ax.axhline(mean(anchor,k),ls='--',color='#ad7025',label='Released STEP175')
        ax.set(title=k,xlabel='Training step',ylabel='Alignment');ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    fig.suptitle('Figure2: same frozen500; available state coverage is recorded separately; missing scores are not zero')
    fig.tight_layout();save(fig,'figure2_state_trajectories')
    case=read(OUT/'qualitative_case_frozen.json');samples=read(ROOT/'data/validation_panel_500.json');sample=next(x for x in samples if x['sample_id']==case['sample_id'])
    qualitative={'sample_id':case['sample_id'],'selection_disclosure':case['selection_disclosure'],'scope':case['scope'],'reference':sample['completion'],'candidates':{}}
    fig,axes=plt.subplots(1,3,figsize=(14,3.8))
    for n,ax in zip(case['checkpoint_steps'],axes):
        p=EVAL/f'checkpoint_{n}/generations.jsonl';text='Pending this authorized checkpoint.'
        if p.exists():
            with p.open() as f:
                for line in f:
                    if not line.strip():continue
                    record=json.loads(line)
                    if record['sample_id']==case['sample_id']:
                        text=record['parsed']['value'];break
            qualitative['candidates'][str(n)]=text
        display=''.join('['+unicodedata.name(c,'U+'+format(ord(c),'X'))+']' if ord(c)>65535 or c=='\u2728' else c for c in text)
        wrapped='\n'.join(textwrap.fill(line,width=47) for line in display.splitlines())
        ax.text(.02,.98,wrapped,ha='left',va='top',transform=ax.transAxes,fontsize=9)
        ax.set_title(f'Step{n}');ax.axis('off')
    reference='Reference: '+sample['completion']
    fig.suptitle('Figure3 proxy: lightsaber-chopsticks thread; exact published example absent from our panel',fontsize=12)
    fig.text(.02,.84,textwrap.fill(reference,width=145),ha='left',va='top',fontsize=9)
    fig.text(.02,.025,'Frozen proxy case; candidate not selected by score. Emoji glyphs use Unicode names; exact original text is retained in figure3_proxy_case.json.',fontsize=8)
    fig.tight_layout(rect=(0,.12,1,.70));save(fig,'figure3_frozen_proxy_case')
    (OUT/'figure3_proxy_case.json').write_text(json.dumps(qualitative,indent=2)+'\n')
    lines=['# HumanLM-Opinion reproduction: current observed results','',f'Updated UTC: {datetime.now(timezone.utc).isoformat()}', '', 'Partial until all authorized evaluations finish. One training trajectory supports both result sets; this is not two independent training runs.', '', '|Model|Overall|Overall n|Six-state n|','|---|---:|---:|---:|']
    for row in rows:lines.append(f"|{row['model']}|{row['overall']:.5f}|{row['overall_n']}|{row['stance_n']}|")
    lines+=['','## Comparability','', 'Published Blog500 IDs, historical subset IDs and exact original initialization revision are unavailable. Our own checkpoints and released175 anchor share the same frozen500 and Judge protocol. Published Blog values are shown on a separate panel. Full resolved differences and parser proofs: official_config_audit_20261128.md. No missing score is converted to zero.', '', '## Uncertainty','', 'Paired user-cluster bootstrap2000 estimates are conditional on the fixed panel and recorded Judge outputs. They do not establish across-seed stability. A confidence interval containing zero is not an equivalence test.']
    for n in current:
        p=OUT/f'checkpoint_{n}_paired_comparison.json'
        if p.exists():
            v=read(p)['references']['base_step0']['overall'];ci=v['primary_user_cluster_bootstrap']['ci95']
            lines.append(f"\nOwn{n} minus Base: {v['paired_difference']:+.5f}; user-cluster95%CI [{ci[0]:+.5f}, {ci[1]:+.5f}].")
    test=EVAL/'paper_test/summary.anthropic.json'
    if test.exists():
        s=read(test);assert s['sample_count']==3364,'Unexpected Paper test scope'
        paper={'checkpoint_step':175,'sample_count':3364,'ours_times100':{k:100*mean(s,k) for k in ['overall',*STATES]},'coverage':{k:s['metrics'][k]['count'] for k in ['overall',*STATES]},'published':ref['paper_opinion_states_times100']['HumanLM'],'published_response_times100':25.6}
        paper['ours_times100']['state_average']=sum(paper['ours_times100'][k] for k in STATES)/6
        (OUT/'paper_opinion_comparison.json').write_text(json.dumps(paper,indent=2)+'\n')
        lines+=['','## Paper full3364 test, preselected175','', '|Metric|Ours x100|Published HumanLM x100|Valid n|','|---|---:|---:|---:|']
        for k in ['overall',*STATES]:
            published=25.6 if k=='overall' else ref['paper_opinion_states_times100']['HumanLM'][k]
            lines.append(f"|{k}|{paper['ours_times100'][k]:.2f}|{published:.1f}|{paper['coverage'][k]}|")
    else:lines+=['','Paper full3364 test remains pending complete276 training and evaluates preselected checkpoint175. No test set has been read by this reporting script.']
    health=[]
    for n in current:
        p=EVAL/f'checkpoint_{n}/generations.jsonl'
        records=[json.loads(line) for line in p.read_text().split('\n') if line.strip()]
        health.append({'step':n,'samples':len(records),'strict_format_valid':current[n]['strict_format_valid_count'],'length_finished':sum(x['finish_reason']=='length' for x in records),'empty_extracted':sum(not x['parsed']['value'].strip() for x in records),'mean_output_tokens':sum(x['output_tokens'] for x in records)/len(records)})
    (OUT/'generation_health_trajectory.json').write_text(json.dumps(health,indent=2)+'\n')
    lines+=['','## Generation limits','', '|Step|Strict format|Token-limit finishes|Empty extracted|Mean output tokens|','|---|---:|---:|---:|---:|']
    for h in health:lines.append(f"|{h['step']}|{h['strict_format_valid']}/{h['samples']}|{h['length_finished']}|{h['empty_extracted']}|{h['mean_output_tokens']:.1f}|")
    lines+=['', 'All checkpoints use the frozen1024-token cap. Longer outputs and token-limit finishes can affect alignment; no mid-run decoding change is made. The official extraction fallback is retained, with strict format validity tracked separately.']
    recovery=EVAL/'checkpoint_225/io_failure_forensics/validated_recovery.json'
    if recovery.exists():
        proof=read(recovery)
        lines+=['','## Output integrity recovery','', 'Checkpoint225 summary initially failed because str.splitlines treated two U+2029 characters inside one valid generated JSON string as line delimiters. All500 original records were recovered unchanged from the persisted volume and verified against requests, raw generation hashes, native extraction and4-gram runtime evidence. The LF-only evaluation reader passed3 regression cases. There was no GPU rerun or resampling. Raw-output SHA256: '+proof['generation_bytes_sha256']+'.']
    lines+=['','## Qualitative scope','',case['scope'],case['selection_disclosure'],'','All datasets, weights, checkpoints and report/plot outputs remain on Pod. Supporting source code may be synchronized locally. No extra model/Judge calls were made for analysis.']
    (OUT/'REPRODUCTION_RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'completed_validation_steps':list(current),'paper_test_complete':test.exists(),'output_dir':str(OUT),'model_calls':0}))
if __name__=='__main__':render()
