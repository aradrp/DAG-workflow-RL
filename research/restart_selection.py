"""Choose the number of training restarts on development DAGs only.

The rule was fixed before any run: for K in CANDIDATES, train every development DAG under the
five protocol seeds with K restarts followed by the 3% cost-floor stage. For each DAG compute
the across-seed coefficient of variation of makespan, energy and cost, and average them.
Choose the smallest K whose mean CV is within 10% of the lowest. The development DAGs come
from the fresh-graph generator with a different seed and different source inputs than the
fresh check set, and no evaluation input is used.

    python -m research.restart_selection --output submission/extended_cost_floor/restart_selection
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmark import Workflow
from benchmark.batch_validate import REAL_SEEDS
from scheduler.run import METRICS, episode, objective_config, train, warm, write_csv
from scheduler.workflow import pack
from .fresh_graphs import generate

DEV_SEED = 20261216
CANDIDATES = (1, 2, 4, 6)
SOURCES = [("S1", "s1_big_tasks500_vms5_ccr1p0_rep2", 500, (650., 2000.)),
           ("S1", "s1_big_tasks500_vms5_ccr1p0_rep5", 500, (650., 2000.)),
           ("S2", "s2_big_tasks750_vms7_ccr1p0_rep3", 750, (650., 2000.)),
           ("S2", "s2_big_tasks750_vms7_ccr1p0_rep6", 750, (650., 2000.)),
           ("S3", "s3_big_tasks1000_vms5_ccr10p0_rep4", 1000, (6600., 20000.)),
           ("S3", "s3_big_tasks1000_vms5_ccr10p0_rep7", 1000, (6600., 20000.))]


def fit(job):
    name, instance, due, seed, restarts = job
    problem = pack(Workflow(instance, due))
    objective = objective_config(cost_floor_episodes=10, cost_floor_tolerance=.03, restarts=restarts)
    actor, _ = train(problem, seed, "full", 20, objective)
    _, totals, *_ = episode(problem, actor, 0, False)
    return {"instance": name, "seed": seed, "restarts": restarts, **dict(zip(METRICS, totals))}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    inputs = args.output / "inputs"
    inputs.mkdir(parents=True, exist_ok=False)
    cases = [generate(inputs, k + 1, *spec, seed=DEV_SEED, prefix="dev") for k, spec in enumerate(SOURCES)]
    warm()
    jobs = [(name, inst, due, seed, k) for name, _, inst, due in cases for seed in REAL_SEEDS
            for k in CANDIDATES]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(fit, jobs))
    write_csv(args.output / "per_run.csv", rows)
    summary = []
    for k in CANDIDATES:
        cvs = []
        for name, *_ in cases:
            x = np.array([[r[m] for m in METRICS[:3]] for r in rows
                          if r["instance"] == name and r["restarts"] == k])
            cvs.append(100. * x.std(axis=0, ddof=1) / x.mean(axis=0))
        cvs = np.array(cvs)
        summary.append({"restarts": k, "episodes_per_run": 20 * k + 10,
                        **{f"mean_cv_{m}": v for m, v in zip(METRICS[:3], cvs.mean(axis=0))},
                        "mean_cv": float(cvs.mean())})
    best = min(r["mean_cv"] for r in summary)
    chosen = min(r["restarts"] for r in summary if r["mean_cv"] <= 1.1 * best)
    for r in summary:
        r["chosen"] = r["restarts"] == chosen
    write_csv(args.output / "summary.csv", summary)
    for r in summary:
        print(f"K={r['restarts']}  episodes {r['episodes_per_run']:3d}  mean across-seed CV "
              f"{r['mean_cv']:.4f}%  {'<- chosen' if r['chosen'] else ''}")


if __name__ == "__main__":
    main()
