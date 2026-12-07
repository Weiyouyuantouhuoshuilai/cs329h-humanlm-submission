"""Check the final manuscript's plotted values and table cells against the replay."""

import argparse
import ast
import csv
import json
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parent
STEPS = (0, 25, 75, 125, 175, 200)
WINDOWS = (50, 100, 150, 200)
STATES = ("stance", "emotion", "belief", "value", "goal", "communication")
PAIRED_METRICS = ("R", "S", "D")
NUMBER = r"[+-]?\d+(?:\.\d+)?"
POINT = rf"\(({NUMBER}),({NUMBER})\)"
ERROR_POINT = POINT + rf"\s*\+=\s*\(0,({NUMBER})\)\s*-=\s*\(0,({NUMBER})\)"


def load_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def section(tex, environment, label):
    """Return the figure or table containing the requested LaTeX label."""
    pattern = rf"\\begin\{{{environment}\*?\}}(.*?)\\end\{{{environment}\*?\}}"
    matches = re.findall(pattern, tex, flags=re.DOTALL)
    (body,) = [body for body in matches if rf"\label{{{label}}}" in body]
    return body


def plots(body):
    return re.findall(r"\\addplot\+\[[^\n]*?coordinates\s*\{([^}]*)\};", body)


def table_rows(body):
    return [
        [cell.strip() for cell in line.removesuffix(r"\\").split("&")]
        for line in body.splitlines()
        if line.endswith(r"\\") and "&" in line
    ]


def check(tex, replay):
    """Compare values at their printed precision, including both error bars."""
    counts = {}

    def number(label, printed, expected, decimals=None):
        if decimals is None:
            decimals = len(printed.partition(".")[2])
        if abs(float(printed) - float(expected)) > 0.5 * 10**-decimals + 1e-12:
            raise ValueError(f"{label}: manuscript {printed}, replay {expected}")
        counts[label] = counts.get(label, 0) + 1

    def curve(label, body, coordinates, values):
        for (x, y), expected_x, value in zip(
            re.findall(POINT, body), coordinates, values, strict=True
        ):
            if int(x) != expected_x:
                raise ValueError(f"{label}: expected x={expected_x}, found x={x}")
            number(label, y, value)

    def interval(label, delta, lo, hi, row):
        for shown, field in zip(
            (delta, lo, hi), ("delta", "user_ci_low", "user_ci_high"), strict=True
        ):
            number(label, shown, row[field])

    def error_bars(label, body, comparison, metric):
        for index, ((x, center, upper, lower), state) in enumerate(
            zip(re.findall(ERROR_POINT, body), STATES, strict=True)
        ):
            if round(float(x)) != index + 1:
                raise ValueError(f"{label}: unexpected position {x} for {state}")
            row = paired[comparison, f"{metric}/{state}"]
            delta = float(row["delta"])
            number(label, center, delta)
            number(label, lower, delta - float(row["user_ci_low"]))
            number(label, upper, float(row["user_ci_high"]) - delta)

    endpoints = {
        (r["run"], int(r["step"]), r["metric"]): r["mean"]
        for r in load_csv(replay / "table_rq_endpoints.csv")
    }
    paired = {
        (r["comparison"], r["metric"]): r
        for r in load_csv(replay / "table_rq_paired.csv")
    }
    fig1 = plots(section(tex, "figure", "fig:joint_trajectories"))
    joint = [(run, metric) for metric in PAIRED_METRICS for run in ("Jorig", "JPAC7", "JTAC", "DS")]
    for (run, metric), body in zip(joint, fig1, strict=True):
        curve("Figure 1", body, STEPS, (endpoints[run, step, metric] for step in STEPS))

    fig2 = plots(section(tex, "figure", "fig:state_diagnostics"))
    for metric, body in zip(("S", "D"), fig2[:2], strict=True):
        error_bars("Figure 2", body, "Jorig:200-Jorig:0", metric)
    lengths = {
        (r["task"], int(r["step"])): r["mean_words"]
        for r in load_csv(PAPER / "data/j_state_lengths.csv")
    }
    rewards = {
        (r["task"], int(r["window_end"])): r["mean_effective_reward"]
        for r in load_csv(PAPER / "data/j_state_training_rewards.csv")
    }
    for task, length_plot, reward_plot in zip(STATES, fig2[2:8], fig2[8:], strict=True):
        curve("Figure 2", length_plot, STEPS, (lengths[task, step] for step in STEPS))
        curve("Figure 2", reward_plot, (1, 2, 3, 4), (rewards[task, step] for step in WINDOWS))

    fig3 = section(tex, "figure", "fig:adaptive_diagnostics")
    comparisons = [(run, metric) for metric in ("S", "D") for run in ("JPAC7", "JTAC")]
    for (run, metric), body in zip(comparisons, plots(fig3), strict=True):
        error_bars("Figure 3", body, f"{run}200-Jorig200", metric)
    exposure = {
        (int(r["window_end"]), r["task"]): r
        for r in load_csv(PAPER / "data/jpac_exposure.csv")
    }
    nodes = re.findall(r"\\node\[font=\\tiny\] at \(axis cs:(\d),(\d)\) \{([+-]\d+)\};", fig3)
    cells = set()
    for window, task, value in nodes:
        key = (WINDOWS[int(window) - 1], (*STATES, "response")[int(task) - 1])
        row = exposure[key]
        if key in cells or int(row["j_pac_groups"]) - int(row["j_groups"]) != int(row["delta_groups"]):
            raise ValueError(f"Figure 3: invalid exposure cell {key}")
        cells.add(key)
        number("Figure 3", value, row["delta_groups"])
    if len(cells) != 28:
        raise ValueError("Figure 3: expected 28 exposure cells")

    fig4 = plots(section(tex, "figure", "fig:specialized_trajectories"))
    experts = {
        (r["group"], r["run"], int(r["step"]), r["metric"]): r["mean"]
        for r in load_csv(PAPER / "data/expert_group_means.csv")
    }
    series = [(group, run, metric) for metric in ("S", "D") for group in ("E1", "E2")
              for run in (group, "Jorig")]
    for (group, run, metric), body in zip(series, fig4[:8], strict=True):
        curve("Figure 4", body, STEPS, (experts[group, run, step, metric] for step in STEPS))
    for run, body in zip(("Jorig", "DR", "ER"), fig4[8:], strict=True):
        curve("Figure 4", body, STEPS, (endpoints[run, step, "R"] for step in STEPS))

    comparisons = (
        "H-Q", "Jorig:200-Jorig:0", "JPAC7200-Jorig200", "JTAC200-Jorig200",
        "DS200-own0", "E_bundle:200-Jorig:200", "DR200-own0", "ER200-own0",
        "DR200-Jorig200", "ER200-Jorig200",
    )
    released = load_csv(replay / "table_1.csv")
    for metric, row in zip(PAIRED_METRICS, released, strict=True):
        lo, hi = ast.literal_eval(row["User-cluster 95% interval"])
        paired["H-Q", metric] = dict(delta=row["Paired change"], user_ci_low=lo, user_ci_high=hi)
    rows = table_rows(section(tex, "table", "tab:paired_results"))[1:]
    for comparison, (_, *cells) in zip(comparisons, rows, strict=True):
        for metric, cell in zip(PAIRED_METRICS, cells, strict=True):
            if cell != "--":
                delta, lo, hi = re.findall(NUMBER, cell)
                interval("Table 2", delta, lo, hi, paired[comparison, metric])

    config_dir = PAPER.parent / "run-configs/J-PAC"
    config = json.loads((config_dir / "config.json").read_text(encoding="utf-8"))
    resolved = json.loads((config_dir / "resolved.json").read_text(encoding="utf-8"))
    science = config["science"]
    actor = resolved["actor_rollout_ref"]["actor"]
    rollout = resolved["actor_rollout_ref"]["rollout"]
    data = resolved["data"]
    training = [
        str(config["execution"]["stop_step"]), f"{science['batch_size']} / {science['group_size']}",
        f"{science['global_mini_trajectories']} trajectories",
        f"$10^{{{int(re.search(r'e([+-]?\d+)$', format(science['learning_rate'], '.0e'))[1])}}}$"
        f" ({science['scheduler']})",
        str(actor["kl_loss_coef"]), str(science["seed"]),
        f"{data['max_prompt_length']:,} / {data['max_response_length']:,}",
        f"{rollout['temperature']} / {rollout['val_kwargs']['temperature']}",
    ]
    printed = [cell for row in table_rows(section(tex, "table", "tab:training_config"))[1:]
               for cell in row[1::2]]
    for actual, expected in zip(printed, training, strict=True):
        if actual != expected:
            raise ValueError(f"Table 1: manuscript {actual!r}, config {expected!r}")
    counts["Table 1"] = len(training)
    expected_counts = {"Figure 1": 72, "Figure 2": 96, "Figure 3": 100, "Figure 4": 66,
                       "Table 1": 8, "Table 2": 60}
    if counts != expected_counts:
        raise ValueError(f"Unexpected check counts: {counts}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-output", type=Path, default=PAPER.parent / "reproduced")
    args = parser.parse_args()
    counts = check((PAPER / "main.tex").read_text(encoding="utf-8"), args.replay_output)
    print(json.dumps({"checks": counts, "total": sum(counts.values())}, indent=2))


if __name__ == "__main__":
    main()
