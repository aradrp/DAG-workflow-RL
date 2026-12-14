"""Matched ablations of the cost-floor stage on 30 synthetic DAGs and three topologies.

Comparators, all retrained from scratch with the same seeds:
  primary     the frozen 20-episode actor (no extra episodes)
  es30        30 ordinary training episodes, budget-matched, no cost-floor stage
  price_only  the same 10 cost-floor episodes spent on the price-premium coefficient only,
              without the surplus_capacity_price input
The full arm is the uniform 3% cost-floor sweep. Positive benefits mean the full arm is lower.

    python -m research.extended_ablation --full cost_floor_tol003 \
        --comparator primary submission --comparator es30 abl_es30 \
        --comparator price_only abl_price_only --output submission/extended_cost_floor/ablations
"""
import argparse
import shutil
from pathlib import Path

import numpy as np

from scheduler.run import METRICS, write_csv
from .analyze import GROUPS, holm, key, raw_pair, read

SYNTHETIC = ("S1", "S2", "S3")
SEED = 20261215


def load(directory):
    rows = {key(r): r for r in read(directory / "per_run.csv") if r["variant"] == "full"}
    if len(rows) != 45:
        raise ValueError(f"{directory} needs 45 primary runs, found {len(rows)}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--comparator", nargs=2, action="append", required=True,
                        metavar=("NAME", "DIRECTORY"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    full = load(args.full)
    rng = np.random.default_rng(SEED)
    paired, groups = [], []
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.full / "per_run.csv", args.output / "full_per_run.csv")
    for name, directory in args.comparator:
        base = load(Path(directory))
        if set(base) != set(full):
            raise ValueError(f"{name} does not match the full arm")
        synthetic = sorted(k for k in full if full[k]["group"] in SYNTHETIC)
        paired += holm([{"comparator": name, **raw_pair([base[k] for k in synthetic],
                                                        [full[k] for k in synthetic], m, rng)}
                        for m in METRICS])
        for group in GROUPS:
            ks = [k for k in full if full[k]["group"] == group]
            for m in METRICS:
                x = np.array([float(base[k][m]) for k in ks])
                y = np.array([float(full[k][m]) for k in ks])
                groups.append({"comparator": name, "group": group, "metric": m, "runs": len(ks),
                               "comparator_mean": x.mean(), "full_mean": y.mean(),
                               "full_benefit_percent": 100. * (x.mean() - y.mean()) / x.mean()
                               if x.mean() else None,
                               "full_lower_in_runs": int(np.sum(y < x)),
                               "comparator_lower_in_runs": int(np.sum(x < y))})
        rows = [r for r in read(Path(directory) / "per_run.csv") if r["variant"] == "full"]
        write_csv(args.output / f"{name}_per_run.csv", rows)
    write_csv(args.output / "paired_synthetic.csv", paired)
    write_csv(args.output / "group_comparison.csv", groups)
    for r in paired:
        print(f"{r['comparator']:11s} {r['metric']:16s} mean {r['mean_percent_benefit']:8.3f}%  "
              f"CI [{r['percent_ci_025']:.3f}, {r['percent_ci_975']:.3f}]  Holm p {r['holm_p']:.4g}  "
              f"r {r['rank_biserial']:.2f}  sig {r['significant_improvement']}")


if __name__ == "__main__":
    main()
