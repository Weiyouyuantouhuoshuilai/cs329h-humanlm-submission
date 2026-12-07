"""Render compact figures using only values recomputed by reproduce.py."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

COLORS = {"R": "#0072B2", "S": "#D55E00", "D": "#009E73"}


def trajectory(ax, steps, metric, label, color, linestyle="-"):
    """Plot only scored checkpoints and leave unobserved endpoints unplotted."""
    pairs = sorted((int(step), metrics[metric][0])
                   for step, metrics in steps.items() if metric in metrics)
    x, y = zip(*pairs)
    ax.plot(x, y, marker="o", ms=4, color=color, lw=1.7, ls=linestyle, label=label)


def format_trajectory(ax, title):
    ax.set(title=title, xlabel="Optimizer step", ylabel="Alignment")
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def errorbar(ax, y, item, color):
    low, high = item["ci_user"]
    value = item["delta"]
    ax.errorbar(value, y, xerr=[[value - low], [high - value]], capsize=3,
                fmt="o", ms=5, lw=1.4, color=color)


def render(out, means, comparisons, dimensions):
    """Write RQ1–RQ4 figures and their metric inputs to the caller's output directory."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelsize": 10, "axes.titlesize": 11})
    files = []

    def save(figure, name):
        filename = name + ".png"
        figure.savefig(out / filename, dpi=170, facecolor="white")
        plt.close(figure)
        files.append(filename)

    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.6), sharey=True, layout="constrained")
    for ax, name, title in zip(axes, ("Jold", "Jorig"), ("Historical run", "J-orig replay"), strict=True):
        for metric, color in COLORS.items():
            trajectory(ax, means[name], metric, metric, color)
        format_trajectory(ax, title)
    axes[0].legend(loc="best", frameon=False)
    save(fig, "figure_rq1_joint_trajectories")

    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.7), layout="constrained")
    ab = comparisons["B:0-A:0"]
    ab_labels = ["R", "S", *(f"S/{dim}" for dim in dimensions)]
    for i, key in enumerate(ab_labels):
        errorbar(axes[0], i, ab[key], COLORS[key[0]])
    axes[0].set(yticks=range(len(ab_labels)), yticklabels=ab_labels,
                xlabel="B minus A", title="Fixed responder and weights")
    axes[0].invert_yaxis()
    axes[0].axvline(0, color="#777777", lw=0.9)
    axes[0].spines[["top", "right"]].set_visible(False)
    for metric, color in COLORS.items():
        trajectory(axes[1], means["DR"], metric, metric, color)
    format_trajectory(axes[1], "D responder from J0")
    axes[1].legend(loc="best", frameon=False)
    save(fig, "figure_rq2_conditioning")

    fig, ax = plt.subplots(figsize=(7.4, 3.4), layout="constrained")
    rows = [
        ("Expert state bundle · D", "E_bundle:200-DS:200", "D"),
        ("Fixed J0 · R", "ER:0-DR:0", "R"),
        ("Fixed J0 · S", "ER:0-DR:0", "S"),
        ("Trained responders · R", "ER:200-DR:200", "R"),
        ("Trained responders · S", "ER:200-DR:200", "S"),
    ]
    for i, (_, label, metric) in enumerate(rows):
        errorbar(ax, i, comparisons[label][metric], COLORS[metric])
    ax.set(yticks=range(len(rows)), yticklabels=[row[0] for row in rows],
           xlabel="E minus D (95% user-cluster interval)", title="Expert state quality and response outcomes")
    ax.invert_yaxis()
    ax.axvline(0, color="#777777", lw=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "figure_rq3_expert_comparison")

    fig = plt.figure(figsize=(11.5, 7.7), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 1.15))
    for i, (metric, title) in enumerate((
        ("R", "Joint models · response R"),
        ("S", "Joint models · response-state S"),
        ("D", "Joint models · direct-state D"),
    )):
        ax = fig.add_subplot(grid[0, i])
        trajectory(ax, means["Jorig"], metric, "J-orig", "#333333")
        trajectory(ax, means["JPAC7"], metric, "J-PAC", "#0072B2")
        trajectory(ax, means["JTAC"], metric, "J-TAC", "#D55E00")
        ax.axvline(50, color="#0072B2", lw=0.85, ls=":", alpha=0.55)
        ax.axvline(35, color="#D55E00", lw=0.85, ls=":", alpha=0.55)
        format_trajectory(ax, title)
        ax.yaxis.set_major_locator(MultipleLocator(0.02 if metric in ("R", "S") else 0.04))
        ax.set_xticks((0, 25, 75, 125, 175, 200))
        if i == 0:
            ax.legend(loc="lower right", frameon=False, fontsize=9)

    ax = fig.add_subplot(grid[1, 0])
    for name, label, color in (
        ("DS", "D-S uniform", "#333333"), ("DPAC", "D-PAC", "#0072B2"), ("TAC", "D-TAC", "#D55E00")
    ):
        trajectory(ax, means[name], "D", label, color)
    format_trajectory(ax, "State-only predictors · direct D")
    ax.legend(loc="best", frameon=False, fontsize=8)

    ax = fig.add_subplot(grid[1, 1:])
    terminal = [
        ("Trained F1 − D responders", "F1R:200-DR:200", ("R", "S", "D")),
        ("Trained D-TAC − D responders", "TACR:200-DR:200", ("R", "S", "D")),
        ("Fixed H, D-PAC − D-S input", "H-DPAC200:200-H-DS200:200", ("R", "S")),
    ]
    labels = []
    positions = []
    for group_index, (group, key, metrics) in enumerate(terminal):
        for metric in metrics:
            position = len(labels) + 0.45 * group_index
            errorbar(ax, position, comparisons[key][metric], COLORS[metric])
            positions.append(position)
            labels.append(f"{group} · {metric}")
    ax.axvline(0, color="#777777", lw=0.9)
    ax.set(yticks=positions, yticklabels=labels, title="Responder contrasts at step 200",
           xlabel="Paired difference (95% user-cluster interval)")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "figure_rq4_allocation")
    return files
