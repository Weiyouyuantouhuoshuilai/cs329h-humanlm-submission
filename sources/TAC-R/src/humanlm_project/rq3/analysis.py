"""Paired R/S and assigned-dimension D summaries from already accepted scores."""
from ..protocol import STATES
from ..research_analysis import paired_response_difference
from .config import GROUPS


def _project(rows, metric, field=None):
    result = []
    for row in rows:
        if row.get("status") != "ok" or row["metric"] != metric:
            continue
        scores = row["scores"]
        if field is None:
            if not all(t in scores for t in STATES):
                continue
            value = sum(scores[t] for t in STATES) / 6
        else:
            value = scores[field]
        result.append({**row, "metric": "response", "scores": {"response": value}})
    return result


def compare_responses(new, baseline, samples, *, draws=5000):
    ids={s['sample_id'] for s in samples}
    new=[r for r in new if r['sample_id'] in ids]
    baseline=[r for r in baseline if r['sample_id'] in ids]
    def compare(left, right):
        result = paired_response_difference(left, right, samples, draws=draws)
        posts = [{**s, "user_id": s["post_id"]} for s in samples]
        result["post_cluster_95_ci"] = paired_response_difference(left, right, posts, draws=draws)["user_cluster_95_ci"]
        return result
    return {"R": compare(_project(new, "response", "response"), _project(baseline, "response", "response")),
            "S_mean": compare(_project(new, "response_states"), _project(baseline, "response_states")),
            "six_S": {t: compare(_project(new, "response_states", t), _project(baseline, "response_states", t)) for t in STATES},
            "intervals": "Exploratory 95% intervals; final comparison family must be frozen before test."}


def compare_direct(expert_scores, baseline, samples, *, draws=5000):
    ids={s['sample_id'] for s in samples}
    expert_scores={e:[r for r in rows if r['sample_id'] in ids] for e,rows in expert_scores.items()}
    baseline=[r for r in baseline if r['sample_id'] in ids]
    dimensions = {}
    for expert, tasks in GROUPS.items():
        for task in tasks:
            current = _project(expert_scores[expert], "direct_" + task, task)
            old = _project(baseline, "direct_" + task, task)
            dimensions[task] = paired_response_difference(current, old, samples, draws=draws)
            dimensions[task]["expert"] = expert
            dimensions[task]["current_mean"] = sum(r["scores"]["response"] for r in current)/len(current) if current else None
            dimensions[task]['current_n']=len(current)
    return {"dimensions": dimensions,
            "group_means": {e: sum(dimensions[t]["current_mean"] for t in ts)/3
                            if all(dimensions[t]["current_mean"] is not None for t in ts) else None
                            for e, ts in GROUPS.items()},
            'six_dimension_macro_mean':sum(dimensions[t]['current_mean'] for t in STATES)/6
                if all(dimensions[t]['current_mean'] is not None for t in STATES) else None,
            'aggregation':'Equal-weight dimension means; dimension sample counts reported separately.',
            "note": "Direct consistency uses the observed reply as reference, not psychological ground truth."}


def with_training_groups(mapping, trained):
    """Per-case equal-weight group means; missing dimensions are never zero."""
    from ..protocol import STATES
    import statistics
    result=dict(mapping)
    trained=list(trained);untrained=[d for d in STATES if d not in trained]
    for family in ('S','D'):
        for name,dimensions in [('trained',trained),('untrained',untrained)]:
            fields=[mapping.get(family+'/'+d,{}) for d in dimensions]
            shared=set.intersection(*(set(f) for f in fields)) if fields else set()
            result[family+'/'+name+'_mean']={
                sid:statistics.mean(f[sid] for f in fields) for sid in shared}
    return result
