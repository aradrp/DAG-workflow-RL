"""Five-seed panel for the extended cost-floor package.

Each synthetic DAG is retrained under the four seeds that the primary protocol does not use,
with the group's own cost-floor tolerance from sources.csv. The 45 package runs are reused.
Group means per seed are compared with the printed DAQ-TORL means as in research.stability.

    python -m research.extended_stability --package submission/extended_cost_floor --workers 4
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmark import Workflow, replay_schedule
from benchmark.batch_validate import REAL_SEEDS, evaluation_plan
from scheduler.run import METRICS, episode, objective_config, official, train, warm, write_csv
from scheduler.workflow import ROOT, pack
from .analyze import GROUPS, read
from .stability import summarize


def fit(job):
    inst, seed, group, root, objective = job
    path = root / "runs" / f"{inst.stem}__seed{seed}"
    path.mkdir(parents=True, exist_ok=False)
    due = ROOT / "deadlines" / (inst.stem + ".csv")
    w = Workflow(inst, due)
    problem = pack(w)
    tic = time.perf_counter()
    actor, logs = train(problem, seed, "full", 20, objective)
    train_s = time.perf_counter() - tic
    np.savez_compressed(path / "policy.npz", theta=actor, variant="full",
                        seed=seed, instance=inst.stem)
    write_csv(path / "training.csv", logs)
    tic = time.perf_counter()
    records, totals, count, _, events, blocks = episode(problem, actor, 0, True)
    latency = time.perf_counter() - tic
    env = official(w, records, events, blocks)
    env.write_schedule(path / "schedule.csv")
    result = replay_schedule(inst, due, path / "schedule.csv")
    np.testing.assert_allclose(totals, [result[m] for m in METRICS])
    return dict(instance=inst.stem, group=group, seed=seed, **{m: result[m] for m in METRICS},
                assignments=len(records), training_s=train_s, inference_s=latency,
                scored_pairs=count, cost_floor_tolerance=objective["cost_floor_tolerance"],
                source="additional")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, default=Path("submission/extended_cost_floor"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    target = args.package / "sensitivity"
    target.mkdir(exist_ok=False)
    tolerance = {}
    for row in read(args.package / "sources.csv"):
        tolerance.setdefault(row["group"], set()).add(float(row["cost_floor_tolerance"]))
    if any(len(v) != 1 for v in tolerance.values()) or set(tolerance) != set(GROUPS):
        raise ValueError("Each group needs exactly one cost-floor tolerance")
    episodes = {int(r["cost_floor_episodes"]) for r in read(args.package / "sources.csv")}
    if len(episodes) != 1:
        raise ValueError("The package mixes cost-floor budgets")
    budget = episodes.pop()
    restarts = {int(r.get("objective_restarts") or 1) for r in read(args.package / "per_run.csv")}
    if len(restarts) != 1:
        raise ValueError("The package mixes restart counts")
    restarts = restarts.pop()
    rows = [dict(instance=r["instance"], group=r["group"], seed=int(r["seed"]),
                 **{m: r[m] for m in METRICS}, assignments=r["assignments"],
                 training_s=r["training_s"], inference_s=r["inference_s"],
                 scored_pairs=r["scored_pairs"],
                 cost_floor_tolerance=r["objective_cost_floor_tolerance"], source="package")
            for r in read(args.package / "per_run.csv")]
    seen = {(r["instance"], int(r["seed"])) for r in rows}
    jobs = [(inst, seed, g, target,
             objective_config(cost_floor_episodes=budget, cost_floor_tolerance=next(iter(tolerance[g])),
                              restarts=restarts))
            for inst, g, _, _ in evaluation_plan(ROOT / "data")
            if g in GROUPS[:3] for seed in REAL_SEEDS if (inst.stem, seed) not in seen]
    warm()
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows.extend(pool.map(fit, jobs))
    write_csv(target / "per_run.csv", rows)
    write_csv(target / "budget.csv", [dict(extra_jobs=len(jobs), reused=len(seen),
              workers=args.workers, wall_s=time.perf_counter() - start,
              episodes_per_job=20 * restarts + budget)])
    summarize(rows, target)
    print(f"Five seeds on 33 workflows, {len(jobs)} additional fits, {len(seen)} reused.")
    for r in read(target / "stability.csv"):
        print(f"{r['group']:11s} {r['metric']:16s} wins {r['wins']}/5  mean {r['mean']}")


if __name__ == "__main__":
    main()
