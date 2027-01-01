"""Render deterministic publication figures from the measured CSV evidence."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np

from .analyze import COMPARATORS, GROUPS, LABEL, read

NAVY = "#14283d"
TEAL = "#007771"
RED = "#c0392b"
SLATE = "#55677b"
ORANGE = "#be7120"
GREY = "#e3eaef"
MUTED = "#a9b7c4"
PALETTE = ("#257de0", "#f47230", "#00a080", "#8a4fd0")
OBJECTIVES = ("Makespan", "Energy", "Cost", "Tardiness")


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "figure.facecolor": "white",
                         "axes.labelcolor": SLATE, "xtick.color": SLATE, "ytick.color": NAVY,
                         "text.color": NAVY, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "xtick.major.size": 0, "ytick.major.size": 0, "ytick.minor.size": 0,
                         "savefig.facecolor": "white", "pdf.fonttype": 42})


def heading(fig, title, subtitle):
    """Left-aligned takeaway and reading guide above the panels of a constrained-layout figure."""
    height = fig.get_size_inches()[1]
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - .78 / height), hspace=.06)
    fig.text(.012, 1 - .10 / height, title, fontsize=14, fontweight="bold", va="top")
    fig.text(.012, 1 - .42 / height, subtitle, fontsize=9.5, color=SLATE, va="top")


def save(fig, folder, tag):
    # A fixed creation date keeps regenerated PDF files byte-identical.
    fig.savefig(folder / f"{tag}.png", dpi=200, bbox_inches="tight", pad_inches=.15)
    fig.savefig(folder / f"{tag}.pdf", bbox_inches="tight", pad_inches=.15, metadata={"CreationDate": None})
    plt.close(fig)


def paper_plot(summary, folder):
    names = ("Makespan", "Energy", "Cost", "Task tardiness")
    fig, axs = plt.subplots(2, 2, figsize=(9.2, 6.2), constrained_layout=True)
    for ax, title, metric in zip(axs.ravel(), names, ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")):
        spots = {r["group"]: r["paper_relative_delta_percent"] for r in summary["paper_comparison"]
                 if r["metric"] == metric}
        y = np.arange(len(GROUPS))
        val = [spots[g] for g in GROUPS]
        low, high = min(0, min(val)), max(max(val), 6.)
        span = high - low
        ax.grid(axis="x", color=GREY, lw=.8)
        ax.set_axisbelow(True)
        ax.axvline(0, color=SLATE, lw=.9)
        ax.axvline(5, color=ORANGE, lw=1.25, linestyle=(0, (3, 3)))
        ax.barh(y, val, height=.56, color=[TEAL if v >= 0 else RED for v in val])
        for k, v in enumerate(val):
            digits = 1 if metric == "sla_tardiness_s" else 3 if abs(v) < .05 else 2
            ax.text(max(v, 0) + .015 * span, k, f"{v:+.{digits}f}%",
                    va="center", fontsize=8.5, color=NAVY if v >= 0 else RED,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": .8})
        ax.set_yticks(y, GROUPS)
        ax.invert_yaxis()
        ax.set_xlim(low - .05 * span if low < 0 else 0, high + .2 * span)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=8)
    heading(fig, "Primary study, 20 episodes: 21 of 24 cells beat the published mean",
            "Percent below the published DAQ-TORL group mean. Right of zero is better. Dashed line: 5% margin.")
    save(fig, folder, "published_comparison")


def ablation_plot(summary, folder):
    rows = {r["baseline"]: r for r in summary["paired_internal"] if r["metric"] == "sla_tardiness_s"}
    fig, ax = plt.subplots(figsize=(9.2, 3.9), constrained_layout=True)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GREY, lw=.8)
    ax.axvline(0, color=SLATE, lw=.9)
    for i, comparator in enumerate(COMPARATORS):
        r = rows[comparator]
        center = r["mean_percent_benefit"]
        low, high = r["percent_ci_025"], r["percent_ci_975"]
        marker = TEAL if r["significant_improvement"] else (RED if high < 0 and r["holm_p"] < .05 else SLATE)
        ax.plot([low, high], [i, i], color=marker, lw=5, alpha=.28, solid_capstyle="round")
        ax.plot(center, i, "o", color=marker, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
        verdict = f"Holm p = {r['holm_p']:.1g}" if r["significant_improvement"] else "not significant"
        ax.text(104, i, f"{center:+.1f}%   {verdict}", va="center", fontsize=9, color=marker)
    ax.set_yticks(np.arange(len(COMPARATORS)), [LABEL[x] for x in COMPARATORS])
    ax.set_ylim(len(COMPARATORS) - .5, -.5)
    ax.set_xlim(-100, 158)
    ax.set_xticks(range(-100, 101, 50))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("Mean tardiness reduction of the full actor versus each control", loc="left")
    heading(fig, "Forecasts cut tardiness. Adaptive weights do not.",
            "30 matched synthetic DAGs. Bands are paired 95% bootstrap intervals. Tests use raw paired differences.")
    save(fig, folder, "tardiness_ablation")


def trace_plot(root, folder):
    examples = ("s1_big_tasks500_vms5_ccr1p0_rep1__seed42", "CyberShake_1000__seed42")
    fig, axs = plt.subplots(2, 2, figsize=(9.2, 5.8), sharex="col", constrained_layout=True,
                           gridspec_kw={"height_ratios": [1., .7]})
    for j, (name, title) in enumerate(zip(examples, ("S1, repeat 1", "CyberShake"))):
        decisions = read(root / "runs" / "full" / name / "decisions.csv")
        t = np.arange(1, len(decisions)+1)
        for k, marker in enumerate("MECL"):
            w = [float(r[f"weight_{marker}"]) for r in decisions]
            axs[0, j].plot(t, w, lw=1.4, color=PALETTE[k], label=OBJECTIVES[k])
        axs[0, j].set_title(title, loc="left", fontweight="bold", fontsize=11)
        axs[0, j].set_ylim(.17, .36)
        a = [int(float(r["scored_pairs"])) for r in decisions]
        axs[1, j].fill_between(t, 1, a, color=TEAL, alpha=.14, lw=0)
        axs[1, j].plot(t, a, color=TEAL, lw=1.3)
        axs[1, j].set_yscale("log")
        axs[1, j].set_ylim(1, 700)
        axs[1, j].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axs[1, j].set_xlabel("Decision")
    axs[0, 0].set_ylabel("Objective weight")
    axs[1, 0].set_ylabel("Pairs scored (log)")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", frameon=False, ncol=4, fontsize=9.5)
    for ax in axs.ravel():
        ax.grid(axis="y", color=GREY, lw=.8)
        ax.set_axisbelow(True)
    heading(fig, "The weights move during a run, and every feasible pair is scored",
            "Top: weight of each objective at every decision. Bottom: ready tasks × free VMs at the same decision.")
    save(fig, folder, "weights_and_coverage")


def floor_plot(summary, folder):
    rows = [x for x in summary["paper_comparison"] if x["metric"] == "makespan_s"]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9.2, 4.1), constrained_layout=True)
    ax.grid(axis="x", color=GREY, lw=.8)
    ax.set_axisbelow(True)
    ax.axvline(95, color=ORANGE, linestyle=(0, (3, 3)), lw=1.5, label="5% margin")
    ax.axvline(100, color=SLATE, lw=1.2, label="Published mean")
    for k, r in enumerate(rows):
        lo = 100. * r["physical_lower_bound"] / r["paper_mean"]
        actual = 100. * r["full_mean"] / r["paper_mean"]
        ax.plot([lo, actual], [k, k], color=MUTED, lw=5., alpha=.55, zorder=1, solid_capstyle="butt")
        ax.scatter(lo, k, marker="|", s=230, lw=2.5, color=NAVY,
                   label="Physical lower bound" if k == 0 else None, zorder=2)
        ax.scatter(actual, k, marker="o", s=75, color=TEAL, edgecolor="white", lw=1.5,
                   label="Primary actor" if k == 0 else None, zorder=3)
    ax.set_yticks(y, [r["group"] for r in rows])
    ax.set_ylim(len(rows) - .5, -.5)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=9.5)
    ax.set_xlim(81, 101)
    ax.set_xticks((85, 90, 95, 100))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    heading(fig, "In four of six groups, a 5% makespan gain is physically impossible",
            "Makespan as a share of the published mean. A lower bound right of the dashed line rules the margin out.")
    save(fig, folder, "makespan_lower_bound")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("submission"))
    args = parser.parse_args()
    summary = json.loads((args.runs / "analysis_summary.json").read_text(encoding="utf-8"))
    figures = args.runs / "figures"
    figures.mkdir(exist_ok=True)
    style()
    paper_plot(summary, figures)
    ablation_plot(summary, figures)
    trace_plot(args.runs, figures)
    floor_plot(summary, figures)


if __name__ == "__main__":
    main()

