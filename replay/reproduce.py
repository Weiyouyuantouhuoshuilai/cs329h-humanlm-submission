"""Recreate the available draft tables and RQ figures from saved numeric outcomes."""
import argparse
import csv
import gzip
import json
import math
import random
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from figures import render

ROOT = Path(__file__).resolve().parent
DIMENSIONS = ("stance", "emotion", "belief", "value", "goal", "communication")
MACROS = ("R", "S", "D")
JUDGES = {
    "haiku": "Haiku 4.5",
    "qwen32": "Qwen3-32B, no thinking",
    "gptoss120": "gpt-oss-120b, low",
    "qwen32_thinking": "Qwen3-32B, thinking",
    "gptoss120_medium": "gpt-oss-120b, medium",
}
DRAWS = 5000
SEED = 329
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")


def load(name):
    """Read one of the bundled gzip-compressed JSON inputs."""
    with gzip.open(ROOT / "input" / name, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def add_macros(runs):
    """Average six equally weighted scores only when the row has all six dimensions."""
    for steps in runs.values():
        for node in steps.values():
            values = node["metrics"]
            for prefix in ("S", "D"):
                keys = [f"{prefix}/{dimension}" for dimension in DIMENSIONS]
                if prefix not in values and all(k in values for k in keys):
                    values[prefix] = [mean(row) if None not in row else None
                                      for row in zip(*(values[k] for k in keys), strict=True)]


def summarize(runs):
    """Return per-node mean and count for every outcome with an observed score."""
    return {
        name: {step: {
            metric: [mean(valid), len(valid)]
            for metric, column in node["metrics"].items()
            if (valid := [score for score in column if score is not None])
        } for step, node in steps.items()}
        for name, steps in runs.items()
    }


@lru_cache(maxsize=16)
def resample_indices(cluster_count, method):
    """Reuse the seeded index stream for comparisons with the same cluster count."""
    if method == "public":
        rng = random.Random(SEED)
        return np.asarray([rng.choices(range(cluster_count), k=cluster_count)
                           for _ in range(DRAWS)], dtype=np.int32)
    rng = np.random.default_rng(SEED)
    return rng.integers(cluster_count, size=(DRAWS, cluster_count), dtype=np.int32)


def bootstrap(deltas, cluster_index, method):
    """Resample clusters with replacement using the recorded protocol for that analysis."""
    grouped = defaultdict(list)
    for item in deltas:
        grouped[item[cluster_index]].append(item[2] - item[3])
    if len(grouped) < 2:
        raise ValueError("At least two clusters are required")
    sums = np.asarray([sum(x) for x in grouped.values()])
    counts = np.asarray([len(x) for x in grouped.values()])
    indices = resample_indices(len(sums), method)
    values = sums[indices].sum(1) / counts[indices].sum(1)
    return [float(x) for x in np.quantile(values, (0.025, 0.975))]


def paired(left, right, key, panels, method="trajectory", with_ci=True, also_valid=()):
    """Pair scores by sample ID and estimate the left-minus-right change on their common valid set."""
    a = dict(zip((tuple(x) for x in panels[left["panel"]]), left["metrics"][key], strict=True))
    b = dict(zip((tuple(x) for x in panels[right["panel"]]), right["metrics"][key], strict=True))
    common = a.keys() & b.keys()
    for reference in also_valid:
        common.intersection_update(tuple(row) for row, score in zip(
            panels[reference["panel"]], reference["metrics"][key], strict=True
        ) if score is not None)
    rows = [(user, post, a[(sid, user, post)], b[(sid, user, post)])
            for sid, user, post in sorted(common)
            if a[(sid, user, post)] is not None and b[(sid, user, post)] is not None]
    left_mean = mean(x[2] for x in rows)
    right_mean = mean(x[3] for x in rows)
    result = {"delta": mean(a - b for _, _, a, b in rows), "n": len(rows),
              "left_mean": left_mean, "right_mean": right_mean}
    if with_ci:
        result["ci_user"] = bootstrap(rows, 0, method)
        if "/" not in key:
            result["ci_post"] = bootstrap(rows, 1, method)
    return result


def table_write(out, name, header, rows):
    with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows([header, *rows])


def draft_tables(out, data, means, expected):
    """Regenerate manuscript Tables 1 through 5 and check all numeric cells against the draft."""
    panels, runs = data["panels"], data["runs"]
    a, b = runs["haiku_H"]["175"], runs["haiku_Q"]["0"]
    overall = {k: paired(a, b, k, panels, method="public") for k in MACROS}
    dims = {dim: {k: paired(a, b, f"{k}/{dim}", panels, with_ci=False) for k in ("S", "D")}
            for dim in DIMENSIONS}
    compare = {name: {
        k: paired(runs[name + "_H"]["175"], runs[name + "_Q"]["0"], k, panels,
                  with_ci=False, also_valid=(a, b))
        for k in MACROS
    } for name in JUDGES}
    t1 = [[label, overall[k]["right_mean"], overall[k]["left_mean"], overall[k]["delta"],
           overall[k]["ci_user"], overall[k]["n"]]
          for label, k in zip(("R", "Mean S", "Mean D"), MACROS)]
    t2 = [[dim.title(), *(dims[dim][k][stat] for k in ("S", "D")
                         for stat in ("right_mean", "left_mean", "delta"))] for dim in DIMENSIONS]
    t3 = [[int(step), *(row[k][0] for k in MACROS), row["S"][1], row["D"][1]]
          for step, row in sorted(means["Jold"].items(), key=lambda x: int(x[0]))]
    t4 = [[label, *(compare[name][k]["delta"] for k in MACROS), compare[name]["S"]["n"]]
          for name, label in JUDGES.items()]
    t5 = [[label, p, r, p + (r or 0)] for name, label in JUDGES.items()
          for p, r in (data["billed_usd"][name],)]
    checked = 0
    for i, rows in enumerate((t1, t2, t3, t4, t5), 1):
        header, *target = expected[str(i)]
        if len(rows) != len(target):
            raise ValueError(f"Table {i}: row count changed")
        for row, ref in zip(rows, target, strict=True):
            for value, shown in zip(row, ref, strict=True):
                if isinstance(value, (str, type(None))):
                    if (value if value is not None else "Not measured") != shown:
                        raise ValueError(f"Table {i}: textual cell mismatch: {value!r}, {shown!r}")
                    continue
                nums = NUMBER.findall(shown)
                values = value if isinstance(value, list) else [value]
                for actual, draft_number in zip(values, nums, strict=True):
                    decimals = len(draft_number.partition(".")[2])
                    tolerance = 0.5 * 10 ** (-decimals) + 1e-12 if decimals else 1e-12
                    if abs(actual - float(draft_number)) > tolerance:
                        raise ValueError(f"Table {i}: {actual} disagrees with draft cell {shown}")
                    checked += 1
        table_write(out, f"table_{i}", header, rows)
    return checked


def named_run(label, runs):
    for model in sorted(runs, key=len, reverse=True):
        if label.startswith(model) and label[len(model):].isdigit():
            return model, label[len(model):]
    raise ValueError(f"Unknown run label {label}")


def split_comparison(key, runs):
    match = re.fullmatch(r"(.+?):(\d+)-(.+?):(\d+)", key)
    if match:
        left, left_step, right, right_step = match.groups()
        return runs[left][left_step], runs[right][right_step]
    left, right = key.split("-", 1)
    model, step = named_run(left, runs)
    if right == "own0":
        return runs[model][step], runs[model]["0"]
    other, other_step = named_run(right, runs)
    return runs[model][step], runs[other][other_step]


def numerical_check(actual, expected, context):
    """Fail when a saved audit value differs beyond floating point roundoff."""
    values = actual if isinstance(actual, list) else [actual]
    targets = expected if isinstance(expected, list) else [expected]
    for computed, saved in zip(values, targets, strict=True):
        if not math.isclose(computed, saved, rel_tol=0, abs_tol=1e-11):
            raise ValueError(f"{context}: computed {computed}; expected {saved}")


def experiment_results(out, data, means, expected):
    """Verify archived means and paired contrasts, then write the RQ tables."""
    panels, runs = data["panels"], data["runs"]
    checked = 0
    for run, steps in expected["historical_means"].items():
        for step, metrics in steps.items():
            for key, value in metrics.items():
                numerical_check(means[run][step][key], value, f"{run} step {step} {key}")
                checked += 1
    comparisons = {}
    for key, metrics in expected["historical_contrasts"].items():
        left, right = split_comparison(key, runs)
        comparisons[key] = {}
        for metric, target in metrics.items():
            value = paired(left, right, metric, panels)
            for col, target_value in target.items():
                numerical_check(value[col], target_value, f"{key} {metric} {col}")
            comparisons[key][metric] = value
            checked += 1

    added = [
        ("ER:0-DR:0", ("R", "S")),
        ("B:0-A:0", ("R", "S", *(f"S/{d}" for d in DIMENSIONS))),
        ("TAC175-DS175", MACROS),
        ("TAC175-DPAC175", ("D",)),
        ("TAC200-DS200", (*MACROS, *(f"{p}/{d}" for p in ("S", "D") for d in DIMENSIONS))),
        ("TAC200-DPAC200", ("D", *(f"D/{d}" for d in DIMENSIONS))),
        ("TAC200-own0", MACROS),
    ]
    for key, metrics in added:
        left, right = split_comparison(key, runs)
        method = "public" if key.startswith("B:") else "trajectory"
        comparisons[key] = {metric: paired(left, right, metric, panels, method)
                            for metric in metrics}

    for key, metrics in expected["reported_contrasts"].items():
        left, right = split_comparison(key, runs)
        comparisons[key] = {}
        for metric, target in metrics.items():
            value = paired(left, right, metric, panels, method="public")
            for column, target_value in target.items():
                numerical_check(value[column], target_value, f"{key} {metric} {column}")
            comparisons[key][metric] = value
            checked += 1

    table_write(out, "table_rq_endpoints", ["run", "step", "metric", "mean", "n"],
                [[run, step, metric, *value] for run, steps in means.items()
                 for step, metrics in steps.items() for metric, value in metrics.items()])
    table_write(out, "table_rq_paired", ["comparison", "metric", "delta", "n", "user_ci_low", "user_ci_high"],
                [[name, metric, item["delta"], item["n"], *item["ci_user"]]
                 for name, compare in comparisons.items() for metric, item in compare.items()])
    return checked, comparisons


def main():
    """Regenerate the manuscript tables and figures in the requested output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "reproduced")
    args = parser.parse_args()
    started = perf_counter()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    data, expected = load("scores.json.gz"), load("expected.json.gz")
    add_macros(data["runs"])
    means = summarize(data["runs"])
    cells = draft_tables(out, data, means, expected["draft"])
    audit_rows, comparisons = experiment_results(out, data, means, expected)
    paths = render(out, means, comparisons, DIMENSIONS)
    receipt = {"status": "passed", "manuscript_tables": 5, "draft_numeric_checks": cells,
               "archived_metric_checks": audit_rows, "figures": paths,
               "bootstrap_replicates": DRAWS, "seed": SEED,
               "elapsed_seconds": round(perf_counter() - started, 2)}
    (out / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
