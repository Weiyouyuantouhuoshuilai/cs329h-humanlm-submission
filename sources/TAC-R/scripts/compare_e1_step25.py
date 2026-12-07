"""Compare completed expert checkpoints with J0 and matching J-orig checkpoints."""
from pathlib import Path
import argparse
from statistics import mean
from humanlm_project.io import read_json, read_jsonl, digest, write_json
from humanlm_project.protocol import STATES
from humanlm_project.rq3.config import GROUPS
from humanlm_project.rq3.analysis import with_training_groups
from humanlm_project.research_analysis import paired_response_difference

BASE = Path('/workspace/humanlm-cache/research/e-core200-v3')
REFERENCE = Path('/workspace/restored-j-orig/evaluations')
ZERO = REFERENCE/'Jorig0'

def project(values):
    return [{'sample_id': sid, 'status': 'ok', 'metric': 'response', 'scores': {'response': v}}
            for sid, v in values.items()]

def score_maps(rows, expert):
    mapping = {}
    for row in rows:
        if row['status'] != 'ok':
            continue
        metric, sid, scores = row['metric'], row['sample_id'], row['scores']
        pairs = ([('R', scores['response'])] if metric == 'response' else
                 [(f'S/{d}', scores[d]) for d in STATES if d in scores] if metric == 'response_states' else
                 [(f'D/{metric[7:]}', scores[metric[7:]])])
        for key, value in pairs:
            values = mapping.setdefault(key, {})
            if sid in values:
                raise ValueError(f'Duplicate score for {key}')
            values[sid] = value
    for family in ('S', 'D'):
        dimensions = [mapping[f'{family}/{d}'] for d in STATES]
        common = set.intersection(*(set(d) for d in dimensions))
        mapping[family] = {sid: mean(d[sid] for d in dimensions) for sid in common}
    mapping = with_training_groups(mapping, GROUPS[expert])
    for family in ('S', 'D'):
        seen = mapping[f'{family}/trained_mean']
        held = mapping[f'{family}/untrained_mean']
        mapping[f'{family}/trained_minus_untrained'] = {
            sid: seen[sid] - held[sid] for sid in seen.keys() & held.keys()
        }
    return mapping

def compare(key, left, right, samples):
    if not key.endswith('/trained_minus_untrained'):
        return paired_response_difference(project(left), project(right), samples)
    # The existing bootstrap requires [0,1]. Center and scale signed gaps,
    # then convert differences and intervals back to the original units.
    a = {sid: (value + 1) / 2 for sid, value in left.items()}
    b = {sid: (value + 1) / 2 for sid, value in right.items()}
    result = paired_response_difference(project(a), project(b), samples)
    result['difference_left_minus_right'] *= 2
    result['user_cluster_95_ci'] = [2 * x for x in result['user_cluster_95_ci']]
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step', type=int, choices=[25,75,125,175,200], default=25)
    parser.add_argument('--expert', choices=tuple(GROUPS), default='E1')
    args = parser.parse_args()
    step, expert = args.step, args.expert
    endpoint = BASE/'endpoints'/expert.lower()
    current = f'{expert}-{step}'
    jorig = f'J-orig-{step}'
    paths = {'J0': ZERO, jorig: REFERENCE/f'Jorig{step}',
             current: endpoint/f'evaluations/{expert}_{step}'}
    previous = {75: 25, 125: 75, 175: 125, 200: 175}.get(step)
    if previous is not None:
        paths[f'{expert}-{previous}'] = endpoint/f'evaluations/{expert}_{previous}'
    samples = read_json(BASE/'inputs/validation500/samples.json')
    panel = digest(samples)
    assert len(samples) == 500 and len({s['sample_id'] for s in samples}) == 500
    baseline = read_json(ZERO/'manifest.json')
    judges = set()
    maps, coverage, evidence = {}, {}, {}
    for label, path in paths.items():
        manifest = read_json(path/'manifest.json')
        summary = read_json(path/'summary.json')
        rows = read_jsonl(path/'scores.jsonl')
        assert read_json(path/'samples.json') == samples and manifest['protocol']['panel_sha256'] == panel
        for key in ('protocol', 'decoding', 'judges_sha256', 'judge_protocol'):
            assert manifest[key] == baseline[key], (label, key)
        assert len(rows) == summary['accepted'] and len(rows)+summary['missing'] == summary['requested'] == 4000
        judges.update(digest(row['score_identity']['judge']) for row in rows)
        maps[label] = score_maps(rows, expert)
        coverage[label] = {'accepted': len(rows), 'missing': summary['missing']}
        evidence[label] = {'manifest': digest(manifest), 'scores': digest(rows)}
    assert len(judges) == 1
    means = {label: {k: {'mean': mean(v.values()), 'n': len(v)} for k,v in m.items()}
             for label,m in maps.items()}
    deltas = {}
    pairs = [(current, 'J0'), (current, jorig), (jorig, 'J0')]
    if previous is not None:
        pairs.append((current, f'{expert}-{previous}'))
    for left,right in pairs:
        deltas[left+' minus '+right] = {
            k: compare(k, maps[left][k], maps[right][k], samples)
            for k in maps[left]}
    data = {'means': means, 'deltas': deltas, 'coverage': coverage, 'evidence': evidence,
            'panel': panel, 'judge': sorted(judges), 'trained': list(GROUPS[expert])}
    lengths = {}
    for label, path in paths.items():
        if not (path/'generations.jsonl').exists():
            continue
        rows = read_jsonl(path/'generations.jsonl')
        lengths[label] = {}
        for task in STATES:
            outputs = [row for row in rows if row['task'] == task]
            words = [len(row['parsed']['value'].split()) for row in outputs
                     if row.get('parsed', {}).get('value')]
            lengths[label][task] = {'mean_words': mean(words) if words else None, 'n': len(words),
                                    'truncated': sum(row.get('finish_reason') == 'length' for row in outputs)}
    data['lengths'] = lengths
    write_json(endpoint/f'analysis/{expert.lower()}_step{step}_vs_jorig.json', data)
    print(__import__('json').dumps(data))

if __name__ == '__main__':
    main()
