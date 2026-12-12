"""Crossed five-seed sensitivity panel. Never pool seed replicates as DAGs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np

from benchmark import Workflow, replay_schedule
from benchmark.batch_validate import REAL_SEEDS, evaluation_plan
from scheduler.run import METRICS, episode, official, train, warm, write_csv
from scheduler.workflow import ROOT, pack
from .analyze import GROUPS, PUBLISHED, read


def extra(job):
    inst, seed, group, root = job
    path = root / "runs" / f"{inst.stem}__seed{seed}"
    path.mkdir(parents=True, exist_ok=False)
    due = ROOT / "deadlines" / (inst.stem + ".csv")
    w = Workflow(inst, due)
    problem = pack(w)
    tic = time.perf_counter()
    actor, logs = train(problem, seed, "full", 20)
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
    return dict(instance=inst.stem, group=group, seed=seed, **result, training_s=train_s,
                inference_s=latency, scored_pairs=count, source="additional")


def summarize(rows, target):
    panel, report = [], []
    for g in GROUPS:
        by_seed = []
        for seed in REAL_SEEDS:
            selected = [r for r in rows if r["group"] == g and int(r["seed"]) == seed]
            n = 10 if g in GROUPS[:3] else 1
            if len(selected) != n or len(set(r["instance"] for r in selected)) != n:
                raise ValueError(f"Incomplete {g} for seed {seed}")
            mean = np.mean([[float(r[m]) for m in METRICS] for r in selected], axis=0)
            by_seed.append(mean)
            for m, x, ref in zip(METRICS, mean, PUBLISHED[g][0]):
                panel.append(dict(group=g, seed=seed, dags=n, metric=m, mean=x,
                                  reference=ref, benefit_pct=100*(1-x/ref),
                                  lower=x < ref, above_five=x < .95*ref))
        for m, values, ref in zip(METRICS, np.array(by_seed).T, PUBLISHED[g][0]):
            report.append(dict(group=g, metric=m, reference=ref, seed42=values[0],
                               mean=values.mean(), sd=values.std(ddof=1),
                               cv_pct=100*values.std(ddof=1)/values.mean() if values.mean() else None,
                               lowest=min(values), highest=max(values),
                               wins=int(sum(values < ref)), above_five=int(sum(values < .95*ref))))
    write_csv(target / "group_by_seed.csv", panel)
    write_csv(target / "stability.csv", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("submission"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    target = args.runs / "sensitivity"
    target.mkdir(exist_ok=False)
    fields = ("instance", "group", "seed", *METRICS, "assignments", "training_s",
              "inference_s", "scored_pairs")
    rows = [dict({k: r[k] for k in fields}, source="primary")
            for r in read(args.runs / "per_run.csv")
            if r["variant"] == "full" and int(r["seed"]) in REAL_SEEDS]
    seen = {(r["instance"], int(r["seed"])) for r in rows}
    jobs = [(inst, seed, g, target) for inst, g, _, _ in evaluation_plan(ROOT / "data")
            if g in GROUPS[:3] for seed in REAL_SEEDS if (inst.stem, seed) not in seen]
    warm()
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows.extend(pool.map(extra, jobs))
    write_csv(target / "per_run.csv", rows)
    write_csv(target / "budget.csv", [dict(extra_jobs=len(jobs), reused=len(seen),
              workers=args.workers, wall_s=time.perf_counter()-start, episodes_per_job=20)])
    summarize(rows, target)
    print(f"Five seeds on 33 workflows, {len(jobs)} additional fits, {len(seen)} reused.")


if __name__ == "__main__":
    main()
