"""Reward-timing study: full lateness at assignment versus lateness accrued per interval.

Both arms train the full actor with identical seeds, budgets and objective weights. Only the
tardiness term of the return differs (see scheduler.run.lateness_signal). Positive benefits
mean the interval arm has the lower value. Synthetic DAGs are matched blocks; scientific
topologies are reported descriptively per seed.

    python -m scheduler.run experiment --variants full --tardiness-timing assignment \
        --gamma 0.995 --output timing/assignment_g0995
    python -m scheduler.run experiment --variants full --tardiness-timing interval \
        --gamma 0.995 --output timing/interval_g0995
    python -m research.timing --assignment timing/assignment_g0995 \
        --interval timing/interval_g0995 --output submission/reward_timing/g0995
"""
import argparse
import shutil
from pathlib import Path

import numpy as np

from scheduler.run import METRICS, write_csv
from .analyze import GROUPS, PUBLISHED, group_summary, holm, key, raw_pair, read

SYNTHETIC = ("S1", "S2", "S3")
SEED = 20261214


def study(assignment, interval, output):
    a = {key(r): r for r in read(assignment / "per_run.csv") if r["variant"] == "full"}
    b = {key(r): r for r in read(interval / "per_run.csv") if r["variant"] == "full"}
    if set(a) != set(b) or len(a) != 45:
        raise ValueError("Both arms need the same 45 primary runs")
    for name, rows in (("assignment", a), ("interval", b)):
        timing = {r["objective_tardiness_timing"] for r in rows.values()}
        if timing != {name}:
            raise ValueError(f"{name} arm was trained with {timing}")
    gammas = {r["objective_gamma"] for r in a.values()} | {r["objective_gamma"] for r in b.values()}
    if len(gammas) != 1:
        raise ValueError(f"Both arms need one discount, found {gammas}")
    rng = np.random.default_rng(SEED)
    keys = sorted(a)
    synthetic = [k for k in keys if a[k]["group"] in SYNTHETIC]
    paired = holm([{"comparison": "interval_vs_assignment", "scope": "synthetic_30",
                    **raw_pair([a[k] for k in synthetic], [b[k] for k in synthetic], m, rng)}
                   for m in METRICS])
    per_group = []
    for group in GROUPS:
        rows = [k for k in keys if a[k]["group"] == group]
        for metric in METRICS:
            x = np.array([float(a[k][metric]) for k in rows])
            y = np.array([float(b[k][metric]) for k in rows])
            ref = PUBLISHED[group][0][METRICS.index(metric)]
            per_group.append({
                "group": group, "metric": metric, "runs": len(rows),
                "assignment_mean": x.mean(), "assignment_sd": x.std(ddof=1),
                "interval_mean": y.mean(), "interval_sd": y.std(ddof=1),
                "interval_benefit_percent": 100. * (x.mean() - y.mean()) / x.mean() if x.mean() else None,
                "assignment_vs_paper_percent": 100. * (ref - x.mean()) / ref,
                "interval_vs_paper_percent": 100. * (ref - y.mean()) / ref,
                "interval_lower_in_runs": int(np.sum(y < x)), "assignment_lower_in_runs": int(np.sum(x < y))})
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "paired_synthetic.csv", paired)
    write_csv(output / "group_comparison.csv", per_group)
    write_csv(output / "group_summary.csv",
              group_summary(list(a.values()), "assignment") + group_summary(list(b.values()), "interval"))
    for name, source in (("assignment", assignment), ("interval", interval)):
        shutil.copy2(source / "per_run.csv", output / f"{name}_per_run.csv")
        shutil.copy2(source / "run_environment.json", output / f"{name}_run_environment.json")
    return gammas.pop(), paired, per_group


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assignment", type=Path, required=True)
    parser.add_argument("--interval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gamma, paired, per_group = study(args.assignment, args.interval, args.output)
    print(f"gamma = {gamma}. Positive benefit: interval arm lower than assignment arm.")
    for row in paired:
        print(f"{row['metric']:16s} mean {row['mean_percent_benefit']:8.3f}%  "
              f"median {row['median_percent_benefit']:8.3f}%  "
              f"95% CI [{row['percent_ci_025']:.3f}, {row['percent_ci_975']:.3f}]  "
              f"Holm p {row['holm_p']:.4f}  r {row['rank_biserial']:.3f}")


if __name__ == "__main__":
    main()
