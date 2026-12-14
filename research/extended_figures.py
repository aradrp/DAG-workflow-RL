"""Figure of both packages against the printed DAQ-TORL means.

    python -m research.extended_figures --package submission/extended_cost_floor

Writes <package>/figures/published_comparison.{png,pdf}. Each panel has its own axis so that
small gains stay visible, and every bar is labelled with its value.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analyze import GROUPS, read
from .figures import GREY, NAVY, RED, SLATE, TEAL, save, style

METRICS = (("makespan_s", "Makespan"), ("energy_j", "Energy"), ("cost_cents", "Cost"),
           ("sla_tardiness_s", "Task tardiness"))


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
    fig, axs = plt.subplots(2, 2, figsize=(9.6, 6.6), constrained_layout=True)
    y = np.arange(len(GROUPS))
    h = .38
    for ax, (metric, title) in zip(axs.ravel(), METRICS):
        ext = np.array([extended[g, metric] for g in GROUPS])
        pri = np.array([primary[g, metric] for g in GROUPS])
        ax.grid(axis="x", color=GREY, lw=.65)
        ax.set_axisbelow(True)
        ax.axvline(0, color=SLATE, lw=.9)
        ax.barh(y - h / 2, ext, height=h, color=[TEAL if v > 0 else RED for v in ext],
                label="Cost-floor package (24/24)")
        ax.barh(y + h / 2, pri, height=h, color="none", edgecolor=[SLATE if v > 0 else RED for v in pri],
                lw=1.1, hatch="////", label="Primary 20 episodes (21/24)")
        low, high = min(0, ext.min(), pri.min()), max(ext.max(), pri.max())
        span = high - low
        ax.set_xlim(low - .08 * span if low < 0 else 0, high + .32 * span)
        decimals = 1 if metric == "sla_tardiness_s" else 3
        for k in range(len(GROUPS)):
            for value, offset, weight in ((ext[k], -h / 2, "bold"), (pri[k], h / 2, "normal")):
                ax.text(max(value, 0) + .015 * span, y[k] + offset, f"{value:+.{decimals}f}%",
                        va="center", fontsize=7.5, color=NAVY if value > 0 else RED,
                        fontweight=weight)
        ax.set_yticks(y, GROUPS)
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=8)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False, fontsize=9)
    fig.supxlabel("Percent lower than the printed DAQ-TORL group mean. Right of zero = better. "
                  "Each panel has its own scale.", fontsize=9, color=SLATE)
    folder = args.package / "figures"
    folder.mkdir(exist_ok=True)
    save(fig, folder, "published_comparison")
    print(f"Wrote {folder / 'published_comparison.png'}")


if __name__ == "__main__":
    main()
