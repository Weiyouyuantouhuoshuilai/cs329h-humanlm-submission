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
    lines=['# A：官方175步冻结模型的500例基准已完成','',
        '2026-12-02。直接复用已完成且通过原始请求审计的gpt-oss-120b medium结果；本次没有新生成、Judge、GPU或云CPU调用，新增费用US$0。','',
        'A=冻结官方HumanLM-Opinion175；输入persona/context，不额外输入独立预测的六维state；response thinking开启。正式A结果为R及六维S。D来自已有独立state任务，仅作为RQ1参照，不能说A的回复使用了这些D输出。','',
        '|指标|A / gpt-oss medium|有效n|同一H500的Haiku参考|','|---|---:|---:|---:|']
    for name in ('R','S_mean','D_mean'):
        v=metrics[name];lines.append(f"|{name}|{v['mean']:.8f}|{v['n']}|{v['Haiku_same_H500_mean']:.8f}|")
    lines+=['','|维度|S：回复体现state|D：独立state预测，RQ1参考|','|---|---:|---:|']
    for state in STATES:lines.append(f"|{state}|{metrics['S_'+state]['mean']:.8f}|{metrics['D_'+state]['mean']:.8f}|")
    lines+=['','所有A均值均使用H完整500例。此前Base→H效应表的S使用Haiku/GPT共同495例，因此H的S均值0.312334并非这里的0.313228；差别来自样本口径，没有重评分。','',
        'Judge固定openai/gpt-oss-120b，OpenRouter仅Crusoe/BF16、reasoning medium、temperature0、max_tokens16384（含reasoning），禁止fallback；官方rubric与解析不变。它是新研究协议，不宣称Haiku数值等效或完整恢复作者历史训练Judge。','',
        '来源：artifacts/open-judge-thinking-summary.json；原始请求审计17541项接受结果，mismatch0。该审计同时覆盖其他Judge；A使用其中H/medium子集。原始数据仍留Modal Volume。此处是已完成实验的汇总复用，不冒充新启动了一轮评测。','',
        '后续两阶段prompt已定稿，见TWO_STAGE_PROMPTS_AND_B_ENTRY_20261202_ZH.md；B入口等待新预算，D架构仍待确认，不启动付费任务。B将与A逐例配对；如共同长度筛选减少覆盖，从同一A缓存取对应子集，不能拿不同样本均值直接相减。','',
        '免费重建本报告：`PYTHONPATH=src .venv-local/bin/python scripts/report_A_baseline.py`。小型汇总在artifacts/A-frozen-baseline-summary.json。可选的远端逐项缓存导入入口已准备，但不是A完成的必要条件。']
    lines+=['','## 六维分别解读与相对Base变化','',
        '以下变化继续复用同一medium校准结果；S为Base/H/Haiku共同有效495例，D完整500例。它们不能用上表H全500的S均值直接减去Base495均值得到。','',
        '|维度|ΔS：H−Base，495例|ΔD：H−Base，500例|','|---|---:|---:|']
    for state in STATES:
        ds=model['metrics']['S_'+state]['endpoint_effect']['open_H_minus_Q']
        dd=model['metrics']['D_'+state]['endpoint_effect']['open_H_minus_Q']
        lines.append(f'|{state}|{ds:+.6f}|{dd:+.6f}|')
    lines+=['',
        '逐维观察：stance在两项均改善；emotion在medium下两项改善，但改善幅度明显比Haiku大；belief在medium下两项改善而Haiku的均值变化为负，对Judge敏感；value的D改善较弱，帖子聚类95%区间跨0；goal的D改善最明显，Haiku方向一致；communication则S升、D降，两个Judge都保留该方向。这里不把不同维度的绝对得分排名当作真实能力难度排名。',
        '',
        'communication在medium下ΔS约+0.08518、ΔD约−0.05343；两种聚类的名义95%区间均保持各自方向，属于探索性证据，不冒充本轮已做多重比较确认。独立D预测并未被A响应消费，所以不能解释为D下降导致response变化或模型不使用内部state。',
        '',
        '对下一阶段的作用：保存全部六维作为B/C的预定诊断，主系统结果仍看R；communication重点追踪，belief/value报告Judge敏感性。B/C若产生改善，需比较同样本、同Judge及匹配训练对照，不能仅靠S和D的绝对分数差声称因果机制成立。']
    (ROOT/'docs/A_BASELINE_500_20261202_ZH.md').write_text('\n'.join(lines)+'\n')
    return summary
if __name__=='__main__':
    result=build();print(json.dumps({'condition':'A','status':result['status'],'R':result['metrics']['R'],
        'S_mean':result['metrics']['S_mean'],'D_aux':result['metrics']['D_mean'],'new_cost_usd':0},ensure_ascii=False,indent=2))
