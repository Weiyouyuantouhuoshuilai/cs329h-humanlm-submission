"""Free B report/replay. Never generates policy outputs or calls a Judge.

Default: render the saved aggregate. --replay-modal: read existing scores and
cluster metadata into memory only, recompute statistics, and save a small receipt.
--run-dir: the same replay against files already on a Pod/remote analysis host.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from humanlm_project.io import digest, read_json, write_json
from humanlm_project.protocol import STATES
from humanlm_project.research_analysis import paired_response_difference

REMOTE = 'research/B500-statev1'


def verify_replay(read):
    hashes = {}
    def load(name, jsonl=False):
        data = read(name)
        hashes[name] = hashlib.sha256(data).hexdigest()
        return [json.loads(line) for line in data.splitlines() if line.strip()] if jsonl else json.loads(data)
    expected = load('result.json')
    # Only grouping metadata is retained in memory; no dataset/output is written locally.
    samples = [{k: row[k] for k in ('sample_id', 'user_id', 'post_id')} for row in load('B/samples.json')]
    if digest([s['sample_id'] for s in samples]) != expected['panel']['sample_ids_sha256']:
        raise ValueError('Replay panel differs from completed B panel')
    rows = {label: load(label + '/scores.jsonl', True) for label in ('A', 'B')}
    posts = [{**s, 'user_id': s['post_id']} for s in samples]
    def contrast(values, post=False):
        result = paired_response_difference(values['B'], values['A'], samples)
        if post:
            result['post_cluster_95_ci'] = paired_response_difference(values['B'], values['A'], posts)['user_cluster_95_ci']
        return result
    numeric = {'B_minus_A_R': contrast(rows, True), 'six_S_changes': {}}
    reflected = {label: [{**r, 'metric': 'response', 'scores': {'response': sum(r['scores'][s] for s in STATES) / len(STATES)}}
                        for r in values if r['metric'] == 'response_states' and r['status'] == 'ok']
                 for label, values in rows.items()}
    numeric['B_minus_A_S_mean'] = contrast(reflected, True)
    for state in STATES:
        projected = {label: [{**r, 'metric': 'response', 'scores': {'response': r['scores'][state]}}
                            for r in values if r['metric'] == 'response_states' and r['status'] == 'ok']
                     for label, values in rows.items()}
        numeric['six_S_changes'][state] = contrast(projected)
    checked = 0
    def equal(actual, prior, path):
        nonlocal checked
        if isinstance(prior, dict):
            if set(actual) != set(prior): raise ValueError('Replay keys differ: ' + path)
            for key in prior: equal(actual[key], prior[key], path + '/' + key)
        elif isinstance(prior, list):
            if len(actual) != len(prior): raise ValueError('Replay length differs: ' + path)
            for i, value in enumerate(prior): equal(actual[i], value, path + '/' + str(i))
        elif isinstance(prior, (int, float)) and not isinstance(prior, bool):
            checked += 1
            if not math.isclose(actual, prior, abs_tol=1e-12, rel_tol=1e-12): raise ValueError('Replay value differs: ' + path)
        elif actual != prior: raise ValueError('Replay metadata differs: ' + path)
    for key in numeric: equal(numeric[key], expected[key], key)
    for label, values in rows.items():
        summary = expected['summaries'][label]
        equal(len(values), summary['accepted'], label + '/accepted')
        for metric, names in [('response', ['response']), ('response_states', STATES)]:
            subset = [r for r in values if r['metric'] == metric and r['status'] == 'ok']
            for name in names:
                mean = sum(r['scores'][name] for r in subset) / len(subset)
                equal(mean, summary['metrics'][metric][name]['mean'], label + '/' + name)
                equal(len(subset), summary['metrics'][metric][name]['n'], label + '/' + name + '/n')
    return {'status': 'passed', 'numeric_values_checked': checked, 'numeric_mismatches': 0,
            'paired_n': len(samples), 'bootstrap_draws': 5000, 'bootstrap_seed': 329,
            'source_sha256': hashes, 'analysis_source_sha256': hashlib.sha256((ROOT / 'src/humanlm_project/research_analysis.py').read_bytes()).hexdigest(),
            'policy_or_Judge_calls': 0, 'cloud_compute_started': False,
            'raw_data_written_locally': False, 'note': 'Scores/cluster metadata transient in-memory; no generations or weights fetched.'}


def interval(values):
    return '[' + ', '.join(f'{x:+.5f}' for x in values) + ']'


def report(data):
    a = data['summaries']['A']['metrics']; b = data['summaries']['B']['metrics']
    r = data['B_minus_A_R']; s = data['B_minus_A_S_mean']
    lines = ['# B相对A：500例结果解读与C／N实验含义', '', '2026-12-02。由 scripts/report_B_endpoint.py 从已保存汇总重建；解释文字是研究判断，数值表由脚本填入。', '',
        '## 条件与证据范围', '',
        'A和B均使用冻结的官方HumanLM-Opinion175，而非原始Qwen Base。A用官方eval_only response主体；B保留主体，追加已确认的六维预测state使用说明。第一阶段独立state预测thinking关闭；两组response thinking均开启。Judge固定gpt-oss-120b medium / Crusoe BF16，保留官方rubric与解析。', '',
        '共同500例、384用户；3,000份H state预测与全部A评分复用。B新增500条回复、1,000项有效R/S评分，零缺失。没有训练或正式test。本轮不声称重现作者历史训练。', '',
        '## 配对结果', '', '|指标|A|B|B−A|95%用户聚类区间|', '|---|---:|---:|---:|---|']
    for name, av, bv, item in [('R', a['response']['response']['mean'], b['response']['response']['mean'], r),
            ('S均值', sum(a['response_states'][x]['mean'] for x in STATES)/6, sum(b['response_states'][x]['mean'] for x in STATES)/6, s)]:
        lines.append(f'|{name}|{av:.5f}|{bv:.5f}|{item["difference_left_minus_right"]:+.5f}|{interval(item["user_cluster_95_ci"])}|')
    for state in STATES:
        item = data['six_S_changes'][state]
        lines.append(f'|S：{state}|{a["response_states"][state]["mean"]:.5f}|{b["response_states"][state]["mean"]:.5f}|{item["difference_left_minus_right"]:+.5f}|{interval(item["user_cluster_95_ci"])}|')
    lines += ['', '区间为5,000次用户整组重采样的配对bootstrap，seed329。先在同一样本上求B−A，再重采样用户；不是两个模型各自均值的区间。', '',
        '## 可以与不可以得出的结论', '',
        'R及六维S点估计全部为正，支持继续验证，但所有用户聚类区间均跨零：尚不能确认稳定改善，也不能宣布没有效果或两组等效。value、goal的观察增幅最大，不代表已证实它们的收益大于其他维度；六维相关，不能视作六条独立证据，逐维结果为未作多重比较校正的探索性分析。', '',
        'R帖子聚类区间为'+interval(r['post_cluster_95_ci'])+'，S均值为'+interval(s['post_cluster_95_ci'])+'。R证据对聚类单位敏感，不能只报告有利区间。这些区间不覆盖生成seed、训练seed或完整Judge重复测量的不确定性。', '',
        'communication的S略升，但区间跨零。S衡量回复体现的状态；D衡量独立预测状态与观察到的人类回复的一致性。B沿用同一冻结预测器与缓存，不能说D得到改善，更不能称为真实心理状态准确率。', '',
        '最终response平均长度A52.024词、B49.410词；无空回复，两组各5例达到生成上限。未见最终回复整体变长，但不能据此称第一阶段state冗长问题已修复。', '',
        '两阶段链路和固定面板可用性已经验证。效果仍不能分离state内容与新增提示说明的作用，也没有证明模型忠实使用每一维state。', '',
        '## 对RQ2及C／N的含义', '',
        '保留C／N配对推进：不能因为B尚不显著就停下，也不能因为六维同向就省略N。当前草案两组均从官方175步模型初始化，以同一模型作KL reference；response-only GRPO、global batch32、group4、学习率1e-6、constant scheduler、50步horizon。C输入冻结H预测state，N不提供外部state；N也允许内部thinking。此研究实验不同于J-fix的276步任务。', '',
        '|比较|回答的问题|', '|---|---|', '|B−A|无需训练，显式state输入方案的推理收益|', '|C−B|显式state条件下继续训练的增量|', '|N−A|普通response继续训练的增量|', '|C−N|训练后两个完整方案的差异|', '',
        '另建议报告(C−B)−(N−A)：最终C−N可能仅保留B−A的起点优势；要判断训练是否放大收益，需比较两组的训练增量。用四组逐例分数联合配对bootstrap，不能相减两个置信区间；无需新增生成/Judge。这是分析建议，尚未增加到现有四对比workflow。', '',
        'C／N仅优化response任务是主动设计：C通过条件输入利用state，不同时更新预测器或六维state reward。不能把它当完整七任务HumanLM再训练。', '',
        '执行注意：固定A/B、预测器和prompt；训练集state cache与validation cache分开，C／N匹配样本顺序及更新预算。保留小规模真实更新与四候选组内Judge检查，B单候选评测不能替代组内reward验收。现有草案25步评100例、50步评500例；早期须与A/B对应同100例比较，最终用500例配对。所有这些是下一步建议，本次没有启动或更改训练。', '',
        '## 费用与复现', '',
        f'Judge账本结算US${data["budget"]["settled_with_fee_buffer"]:.8f}，含6%缓冲；US$10计算/存储项是预留，不是实际账单。原始请求、输出、评分及费用记录在Modal Volume cs329h-humanlm-training:/research/B500-statev1。', '',
        '免费重建本文：PYTHONPATH=src .venv-local/bin/python scripts/report_B_endpoint.py。加 --replay-modal 可只读读取评分/分组，在内存重算并核对R、S、六维、用户/帖子区间；不启动云函数、不调用Judge、不下载权重或原始生成、不将数据集写入本地。Pod已有文件时可用 --run-dir /workspace/humanlm-cache/research/B500-statev1。', '',
        '来源：artifacts/B500-statev1-summary.json；分析实现：src/humanlm_project/research_analysis.py。历史结果保存与复现边界另见 EVALUATION_ASSETS_AND_REPRODUCIBILITY_20261202_ZH.md。']
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary', type=Path, default=ROOT/'artifacts/B500-statev1-summary.json')
    p.add_argument('--output', type=Path, default=ROOT/'docs/B_AB_ANALYSIS_AND_NEXT_STEPS_20261202_ZH.md')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--replay-modal', action='store_true')
    group.add_argument('--run-dir', type=Path)
    a = p.parse_args()
    if a.replay_modal:
        from humanlm_project.credentials import load_project_env
        load_project_env(ROOT, required=('MODAL_TOKEN_ID', 'MODAL_TOKEN_SECRET'))
        import modal
        volume = modal.Volume.from_name('cs329h-humanlm-training', create_if_missing=False)
        receipt = verify_replay(lambda name: b''.join(volume.read_file(REMOTE+'/'+name)))
        data = json.loads(b''.join(volume.read_file(REMOTE+'/result.json')))
    elif a.run_dir:
        receipt = verify_replay(lambda name: (a.run_dir/name).read_bytes())
        data = read_json(a.run_dir/'result.json')
    else:
        receipt = None
        data = read_json(a.summary)
    if receipt:
        write_json(ROOT/'artifacts/B500-analysis-replay-20261202.json', receipt)
        print(json.dumps(receipt, ensure_ascii=False))
    text = report(data);a.output.parent.mkdir(parents=True, exist_ok=True);a.output.write_text(text)
    print('Report written: '+str(a.output))


if __name__ == '__main__': main()
