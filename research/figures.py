"""Render deterministic publication figures from the measured CSV evidence."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .analyze import COMPARATORS, GROUPS, LABEL, read

NAVY = "#14283d"
TEAL = "#007771"
RED = "#aa493d"
SLATE = "#55677b"
ORANGE = "#be7120"
GREY = "#dce6ed"
PALETTE = ("#065a82", "#008777", "#9c5f21", "#963f62")


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "figure.facecolor": "white",
                         "axes.labelcolor": NAVY, "xtick.color": SLATE, "ytick.color": SLATE,
                         "text.color": NAVY, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "savefig.facecolor": "white", "pdf.fonttype": 42})


def save(fig, folder, tag):
    fig.savefig(folder / f"{tag}.png", dpi=180, bbox_inches="tight", pad_inches=.13)
    fig.savefig(folder / f"{tag}.pdf", bbox_inches="tight", pad_inches=.13)
    plt.close(fig)


def paper_plot(summary, folder):
    names = ("Makespan", "Energy", "Cost", "Task tardiness")
    fig, axs = plt.subplots(2, 2, figsize=(8.3, 5.6), constrained_layout=True)
    for ax, title, metric in zip(axs.ravel(), names, ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")):
        spots = {r["group"]: r["paper_relative_delta_percent"] for r in summary["paper_comparison"]
                 if r["metric"] == metric}
        y = np.arange(len(GROUPS))
        val = [spots[g] for g in GROUPS]
        ax.grid(axis="x", color=GREY, lw=.65)
        ax.set_axisbelow(True)
        ax.axvline(0, color=SLATE, lw=.8)
        ax.axvline(5, color=ORANGE, lw=1.25, linestyle=(0, (3, 3)))
        ax.barh(y, val, height=.57, color=[TEAL if v >= 0 else RED for v in val])
        ax.set_yticks(y, GROUPS)
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(min(min(val) * 1.10, -1), max(max(val) * 1.1, 6.))
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0 if title == "Task tardiness" else 1))
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=8)
    fig.supxlabel("Relative benefit versus published group mean. Positive values favor the proposed actor.",
                  fontsize=9, color=SLATE)
    save(fig, folder, "published_comparison")


def ablation_plot(summary, folder):
    rows = {r["baseline"]: r for r in summary["paired_internal"] if r["metric"] == "sla_tardiness_s"}
    fig, ax = plt.subplots(figsize=(8.2, 3.0), constrained_layout=True)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GREY, lw=.75)
    ax.axvline(0, color=SLATE, lw=.9)
    for i, comparator in enumerate(COMPARATORS):
        r = rows[comparator]
        center = r["mean_percent_benefit"]
        low, high = r["percent_ci_025"], r["percent_ci_975"]
        marker = TEAL if r["significant_improvement"] else (RED if high < 0 and r["holm_p"] < .05 else SLATE)
        ax.errorbar(center, i, xerr=[[center-low], [high-center]], fmt="o", color=marker,
                    elinewidth=2., markersize=6, capsize=4)
    ax.set_yticks(np.arange(len(COMPARATORS)), [LABEL[x] for x in COMPARATORS])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("Mean per-DAG tardiness benefit and paired 95% bootstrap interval")
    ax.tick_params(axis="y", length=0)
    save(fig, folder, "tardiness_ablation")


def trace_plot(root, folder):
    examples = ("s1_big_tasks500_vms5_ccr1p0_rep1__seed42", "CyberShake_1000__seed42")
    fig, axs = plt.subplots(2, 2, figsize=(8.2, 4.7), sharex="col", constrained_layout=True,
                           gridspec_kw={"height_ratios": [1., .7]})
    for j, (name, title) in enumerate(zip(examples, ("S1 repeat 1", "CyberShake"))):
        decisions = read(root / "runs" / "full" / name / "decisions.csv")
        t = np.arange(1, len(decisions)+1)
        for k, marker in enumerate("MECL"):
            w = [float(r[f"weight_{marker}"]) for r in decisions]
            axs[0, j].plot(t, w, lw=1., color=PALETTE[k], label=marker, alpha=.92)
        axs[0, j].set_title(title, loc="left", fontweight="bold", fontsize=11)
        axs[0, j].set_ylim(.16, .44)
        a = [int(float(r["scored_pairs"])) for r in decisions]
        axs[1, j].plot(t, a, color=TEAL, lw=1.)
        axs[1, j].set_yscale("log")
        axs[1, j].set_xlabel("Decision")
    axs[0, 0].set_ylabel("Objective weight")
    axs[1, 0].set_ylabel("Pairs scored")
    axs[0, 1].legend(loc="upper right", frameon=False, ncol=4, labelcolor=NAVY, fontsize=8)
    for ax in axs.ravel():
        ax.grid(axis="y", color=GREY, lw=.7)
        ax.set_axisbelow(True)
    save(fig, folder, "weights_and_coverage")


def floor_plot(summary, folder):
    rows = [x for x in summary["paper_comparison"] if x["metric"] == "makespan_s"]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8.2, 3.25), constrained_layout=True)
    ax.axvline(95, color=ORANGE, linestyle=(0, (3, 3)), lw=1.5, label="95% target")
    ax.axvline(100, color=SLATE, lw=1., label="Published mean")
    for k, r in enumerate(rows):
        lo = 100. * r["physical_lower_bound"] / r["paper_mean"]
        actual = 100. * r["full_mean"] / r["paper_mean"]
        ax.plot([lo, actual], [k, k], color=GREY, lw=3., zorder=1)
        ax.scatter(lo, k, marker="|", s=150, color=RED if lo >= 95 else TEAL,
                   label="Physical lower bound" if k == 0 else None, zorder=2)
        ax.scatter(actual, k, marker="o", s=25, color=NAVY, label="Proposed actor" if k == 0 else None, zorder=2)
    ax.set_yticks(y, [r["group"] for r in rows])
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(.52, 1.13), ncol=4, frameon=False, fontsize=8)
    ax.set_xlabel("Makespan as a share of the published group mean")
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlim(80, 102)
    ax.tick_params(axis="y", length=0)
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

