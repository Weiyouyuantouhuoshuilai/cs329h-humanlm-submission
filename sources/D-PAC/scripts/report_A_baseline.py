"""Materialize A from already-audited local aggregates. No network, policy generation or scoring."""
import json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.io import read_json,write_json
from humanlm_project.judge_profile import frozen_judges,profile_identity
from humanlm_project.research import H
from humanlm_project.protocol import STATES

def build():
    source=ROOT/'artifacts/open-judge-thinking-summary.json';data=read_json(source)
    audit=data['request_audit'];model=data['models']['gptoss120_medium']
    if data['sample_count']!=500 or audit['status']!='passed' or audit['mismatches'] or model['accepted_jobs']!=8000:
        raise ValueError('Existing full500 medium calibration/audit incomplete')
    metrics={}
    for name in ('R','S_mean','D_mean',*['S_'+s for s in STATES],*['D_'+s for s in STATES]):
        row=model['metrics'][name]['policies']['H']
        if row['n']!=500:raise ValueError('A must use all500 H examples, not the paired495 panel')
        metrics[name]={'mean':row['open_mean'],'n':row['n'],'Haiku_same_H500_mean':row['reference_mean']}
    summary={'condition':'A','status':'completed_by_exact_existing_result_reuse','model':H,'panel_n':500,
        'judge_protocol':frozen_judges()['protocol_id'],'judges_sha256':profile_identity(),
        'policy_response_thinking':True,'external_state_conditioning':False,'direct_state_thinking':False,
        'response_generation':{'temperature':.4,'top_p':1,'top_k':-1,'max_new_tokens':1024,'seed':0,'no_repeat_ngram_size':4},
        'core_metrics':['R','S_mean',*['S_'+s for s in STATES]],
        'auxiliary_D_note':'Separate independent state elicitation reused for RQ1; not an input to A responses.',
        'metrics':metrics,'source_aggregate_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'source_aggregate':str(source),'source_audit_accepted_calls':audit['accepted_primary_and_repeat_calls_checked'],
        'new_model_calls':0,'new_gpu_calls':0,'new_cloud_CPU_calls':0,'new_cost_usd':0,
        'remote_native_score_cache_import_status':'entry prepared; not rerun because existing audited results suffice',
        'B_status':'prompt_approved_entry_ready_pending_paid_budget'}
    write_json(ROOT/'artifacts/A-frozen-baseline-summary.json',summary)
    lines=['# A. Frozen released step-175 model on the 500-example panel','',
        'December 2, 2026. Reuses the existing gpt-oss-120b medium scores after the request audit. No new generation, Judge calls or cloud compute were used.','',
        'A uses the released HumanLM-Opinion step-175 weights with persona and context as inputs. Response thinking is enabled. Its primary metrics are R and six-dimensional S. The separate D predictions were scored for RQ1 and never entered the response prompt.','',
        '|Outcome|A / gpt-oss medium|Valid n|Haiku on the same H500 panel|','|---|---:|---:|---:|']
    for name in ('R','S_mean','D_mean'):
        v=metrics[name];lines.append(f"|{name}|{v['mean']:.8f}|{v['n']}|{v['Haiku_same_H500_mean']:.8f}|")
    lines+=['','|Dimension|S in the response|D from separate prompts (RQ1)|','|---|---:|---:|']
    for state in STATES:lines.append(f"|{state}|{metrics['S_'+state]['mean']:.8f}|{metrics['D_'+state]['mean']:.8f}|")
    lines+=['','The A means use the full H panel. The earlier Base-to-H S comparison used the 495 examples valid for both Haiku and gpt-oss. H mean S was 0.312334 on that subset and 0.313228 on the full panel. Both use the same saved scores.','',
        'The Judge was openai/gpt-oss-120b with medium reasoning, temperature 0 and max_tokens 16384 including reasoning, on OpenRouter routed only to Crusoe BF16. The rubric and parser were retained. This protocol was introduced for the new experiments.','',
        'Source: artifacts/open-judge-thinking-summary.json. The request audit found zero mismatches in 17,541 accepted results across Judges. A uses the H/medium subset. Raw records remain on the Modal volume.','',
        'The two-stage prompt is documented in TWO_STAGE_PROMPTS_AND_B_ENTRY_20261202_ZH.md. B was planned as a paired comparison with A. If input limits reduce B coverage, select the matching rows from the A cache.','',
        'Rebuild with PYTHONPATH=src .venv-local/bin/python scripts/report_A_baseline.py. The summary is in artifacts/A-frozen-baseline-summary.json.']
    lines+=['','## Changes from Base by dimension','',
        'These changes reuse the medium calibration results. S uses 495 common-valid examples across Base, H and Haiku. D uses all 500 examples.','',
        '|Dimension|ΔS, H−Base (495 examples)|ΔD, H−Base (500 examples)|','|---|---:|---:|']
    for state in STATES:
        ds=model['metrics']['S_'+state]['endpoint_effect']['open_H_minus_Q']
        dd=model['metrics']['D_'+state]['endpoint_effect']['open_H_minus_Q']
        lines.append(f'|{state}|{ds:+.6f}|{dd:+.6f}|')
    lines+=['',
        'Stance improves in both measures. Emotion improves in both and the gains are larger with medium than with Haiku. Belief improves with medium and falls on average with Haiku. Value D has a post-cluster interval crossing zero. Goal has the largest D gain and agrees in direction with Haiku. Communication S rises and D falls under both Judges.',
        '',
        'For communication, medium gives ΔS of about +0.08518 and ΔD of about −0.05343. The nominal intervals for both clustering units retain the directions. The comparisons are exploratory. A never consumes the separate D output, so the comparison does not identify a causal role for those predictions.',
        '',
        'Keep R as the main outcome and retain all six dimensions for B and C. Report Judge sensitivity for belief and value and track communication in both tasks. Evaluate any B or C gains on paired examples under a common Judge and a matched training control.']
    (ROOT/'docs/A_BASELINE_500_20261202_ZH.md').write_text('\n'.join(lines)+'\n')
    return summary
if __name__=='__main__':
    result=build();print(json.dumps({'condition':'A','status':result['status'],'R':result['metrics']['R'],
        'S_mean':result['metrics']['S_mean'],'D_aux':result['metrics']['D_mean'],'new_cost_usd':0},ensure_ascii=False,indent=2))
