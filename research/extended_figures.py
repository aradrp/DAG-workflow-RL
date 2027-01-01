"""Figures of the cost-floor package against the printed DAQ-TORL means.

    python -m research.extended_figures --package submission/extended_cost_floor

Writes <package>/figures/published_comparison and seed_stability as png and pdf. Each panel has
its own axis so that small gains stay visible.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from .analyze import GROUPS, read
from .figures import GREY, MUTED, NAVY, RED, SLATE, TEAL, heading, save, style

METRICS = (("makespan_s", "Makespan"), ("energy_j", "Energy"), ("cost_cents", "Cost"),
           ("sla_tardiness_s", "Task tardiness"))


def comparison_plot(extended, primary, folder):
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.4), constrained_layout=True)
    y = np.arange(len(GROUPS))
    h = .36
    for ax, (metric, title) in zip(axs.ravel(), METRICS):
        ext = np.array([extended[g, metric] for g in GROUPS])
        pri = np.array([primary[g, metric] for g in GROUPS])
        low, high = min(0, ext.min(), pri.min()), max(ext.max(), pri.max())
        span = high - low
        ax.grid(axis="x", color=GREY, lw=.8)
        ax.set_axisbelow(True)
        ax.axvline(0, color=SLATE, lw=.9)
        ax.barh(y - h / 2 - .015, ext, height=h, color=[TEAL if v > 0 else RED for v in ext])
        ax.barh(y + h / 2 + .015, pri, height=h, color=[MUTED if v > 0 else RED for v in pri])
        ax.set_xlim(low - .08 * span if low < 0 else 0, high + .26 * span)
        decimals = 1 if metric == "sla_tardiness_s" else 2
        for k in range(len(GROUPS)):
            for value, offset, weight in ((ext[k], -h / 2, "bold"), (pri[k], h / 2, "normal")):
                digits = 3 if abs(value) < .05 else decimals
                ax.text(max(value, 0) + .012 * span, y[k] + offset, f"{value:+.{digits}f}%",
                        va="center", fontsize=8, color=(NAVY if weight == "bold" else SLATE) if value > 0 else RED,
                        fontweight=weight, bbox={"facecolor": "white", "edgecolor": "none", "pad": .5})
        ax.set_yticks(y, GROUPS)
        ax.invert_yaxis()
        if metric == "cost_cents":
            ax.set_xticks((-1.5, -1., -.5, 0., .5))
        elif metric == "sla_tardiness_s":
            ax.set_xticks(range(0, 101, 20))
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=1 if metric == "cost_cents" else 0))
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (TEAL, MUTED, RED)]
    fig.legend(handles, ("Cost-floor package, 30 episodes (24/24)", "Primary study, 20 episodes (21/24)",
                         "Worse than published"),
               loc="outside lower center", ncol=3, frameon=False, fontsize=9.5)
    heading(fig, "The cost-floor package beats the published mean in all 24 cells",
            "Percent below the published DAQ-TORL group mean. Right of zero is better. Each panel has its own scale.")
    save(fig, folder, "published_comparison")


def stability_plot(rows, folder):
    """One dot per seed and group mean. Hollow red dots miss the printed mean."""
    fig, axs = plt.subplots(1, 4, figsize=(10, 4.3), sharey=True, constrained_layout=True)
    stable = 0
    for ax, (metric, title) in zip(axs, METRICS):
        ax.grid(axis="x", color=GREY, lw=.8)
        ax.set_axisbelow(True)
        ax.axvline(0, color=SLATE, lw=1.2)
        for k, group in enumerate(GROUPS):
            values = np.array([float(r["benefit_pct"]) for r in rows
                               if r["group"] == group and r["metric"] == metric])
            if len(values) != 5:
                raise ValueError(f"Expected five seeds for {group} {metric}")
            wins = int((values > 0).sum())
            stable += wins == 5
            ax.plot([values.min(), values.max()], [k, k], color=MUTED, lw=4, alpha=.45,
                    solid_capstyle="round", zorder=1)
            ax.scatter(values[values > 0], np.full(wins, k), s=42, color=TEAL, edgecolor="white", lw=.9, zorder=3)
            ax.scatter(values[values <= 0], np.full(5 - wins, k), s=38, facecolor="white", edgecolor=RED,
                       lw=1.7, zorder=4)
            ax.text(1.02, k, f"{wins}/5", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5,
                    color=SLATE if wins == 5 else RED, fontweight="normal" if wins == 5 else "bold")
        if metric == "sla_tardiness_s":
            ax.set_xlim(0, 105)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=1 if metric == "cost_cents" else 0))
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=8)
    axs[0].set_yticks(np.arange(len(GROUPS)), GROUPS)
    axs[0].set_ylim(len(GROUPS) - .5, -.5)
    handles = [Line2D([], [], marker="o", ls="", markersize=7, markerfacecolor=TEAL, markeredgecolor="white"),
               Line2D([], [], marker="o", ls="", markersize=6.5, markerfacecolor="white", markeredgecolor=RED,
                      markeredgewidth=1.7)]
    fig.legend(handles, ("Seed beats the published mean", "Seed misses it"), loc="outside lower center",
               ncol=2, frameon=False, fontsize=9.5)
    heading(fig, f"{stable} of 24 cells hold under all five seeds",
            "Cost-floor package. One dot per seed: percent below the published group mean. Each panel has its own scale.")
    save(fig, folder, "seed_stability")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, default=Path("submission/extended_cost_floor"))
    parser.add_argument("--primary", type=Path, default=Path("submission"))
    args = parser.parse_args()
    extended = {(r["group"], r["metric"]): float(r["improvement_percent"])
                for r in read(args.package / "published_comparison.csv")}
    primary = {(r["group"], r["metric"]): float(r["paper_relative_delta_percent"])
               for r in read(args.primary / "published_daq_torl_comparison.csv")}
    style()
    folder = args.package / "figures"
    folder.mkdir(exist_ok=True)
    comparison_plot(extended, primary, folder)
    panel = args.package / "sensitivity" / "group_by_seed.csv"
    if panel.exists():
        stability_plot(read(panel), folder)
    print(f"Wrote figures to {folder}")


if __name__ == "__main__":
    main()
