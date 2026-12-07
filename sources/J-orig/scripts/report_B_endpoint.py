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
    lines = ['# B versus A on the 500-example panel', '', 'December 2, 2026. This script rebuilds the tables from saved summaries.', '',
        '## Evaluation protocol', '',
        'A and B both use the frozen released HumanLM-Opinion step-175 model. A uses the official eval_only response prompt. B adds the approved instruction for using the six predicted states. The independent state predictions use thinking off, and both response stages use thinking on. The Judge is gpt-oss-120b medium on Crusoe BF16 with the official rubric and parser.', '',
        'The paired panel has 500 examples from 384 users. We reused all A scores and the 3,000 H state predictions. B adds 500 replies and 1,000 valid R/S judgments, with no missing scores. The experiment required no training and used only validation.', '',
        '## Paired results', '', '|Outcome|A|B|B−A|95% user-cluster interval|', '|---|---:|---:|---:|---|']
    for name, av, bv, item in [('R', a['response']['response']['mean'], b['response']['response']['mean'], r),
            ('Mean S', sum(a['response_states'][x]['mean'] for x in STATES)/6, sum(b['response_states'][x]['mean'] for x in STATES)/6, s)]:
        lines.append(f'|{name}|{av:.5f}|{bv:.5f}|{item["difference_left_minus_right"]:+.5f}|{interval(item["user_cluster_95_ci"])}|')
    for state in STATES:
        item = data['six_S_changes'][state]
        lines.append(f'|S: {state}|{a["response_states"][state]["mean"]:.5f}|{b["response_states"][state]["mean"]:.5f}|{item["difference_left_minus_right"]:+.5f}|{interval(item["user_cluster_95_ci"])}|')
    lines += ['', 'The bootstrap uses 5,000 user-cluster draws with seed 329 and resamples the paired per-example B−A differences.', '',
        '## Interpretation', '',
        'R and all six S dimensions have positive point estimates. Every user-cluster interval crosses zero. Value and goal have the largest observed gains. Dimension-level intervals are exploratory and unadjusted for multiple comparisons.', '',
        'Post-cluster intervals were '+interval(r['post_cluster_95_ci'])+' for R and '+interval(s['post_cluster_95_ci'])+' for mean S. The R result is sensitive to the clustering unit. The intervals condition on the draws used for generation, training and scoring.', '',
        'Communication S rises slightly and its interval crosses zero. S measures states expressed in the response. D measures consistency of separate state predictions with the human reply. B reuses the frozen predictor and its cache.', '',
        'Mean response length is 52.024 words for A and 49.410 for B. There were no empty replies and each arm reached the generation cap on five examples.', '',
        'The two-stage pipeline ran on the fixed panel. The comparison combines the effects of the predicted content and the instruction added to the response prompt.', '',
        '## Implications for the planned C/N comparison', '',
        'The December 2 plan initializes both C and N from released step 175 and uses it as the KL reference. Both use response-only GRPO, global batch 32, group size 4, learning rate 1e-6, a constant schedule and 50 steps. C receives frozen H predictions. N omits external states and still allows response thinking.', '',
        '|Comparison|Quantity|', '|---|---|', '|B−A|Inference-time change from explicit state input|', '|C−B|Training gain with explicit states|', '|N−A|Training gain without explicit states|', '|C−N|Difference between the trained conditions|', '',
        'The proposed difference in gains is (C−B)−(N−A). Estimating it needs a paired bootstrap of all four saved scores together. That contrast was outside this script.', '',
        'C and N each optimize the response objective. The predictor supplying C’s states remains frozen.', '',
        'The proposed evaluations used 100 examples at step 25 and 500 at step 50. Match A/B to the corresponding subset and keep training caches separate from the validation cache. The training and four-candidate reward checks were planned separately.', '',
        '## Cost and replay', '',
        f'The Judge ledger recorded US${data["budget"]["settled_with_fee_buffer"]:.8f} including a 6% fee buffer. The US$10 compute and storage entry is reserved. The original requests, outputs and scores are in Modal Volume cs329h-humanlm-training:/research/B500-statev1.', '',
        'Rebuild with PYTHONPATH=src .venv-local/bin/python scripts/report_B_endpoint.py. Use --replay-modal to read saved scores and recompute the metrics and clustered intervals. Use --run-dir /workspace/humanlm-cache/research/B500-statev1 for saved scores already on a pod. The replay issues no new Judge or GPU calls.', '',
        'Source: artifacts/B500-statev1-summary.json. The analysis is in src/humanlm_project/research_analysis.py. The evaluation archive notes are in EVALUATION_ASSETS_AND_REPRODUCIBILITY_20261202_ZH.md.']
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
