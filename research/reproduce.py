"""Retrain each primary actor, check the complete audit and replay all files."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmark import Workflow, replay_schedule
from scheduler.run import episode, train, warm, METRICS, EVENT_FIELDS, VARIANTS
from scheduler.workflow import ROOT, pack
from .analyze import read
from .verify import verify


def check(job):
    root, row = job
    variant = row.get("variant", "full")
    inst, seed = row["instance"], int(row["seed"])
    name = f"{inst}__seed{seed}"
    file, due = ROOT/"data"/(inst+".json"), ROOT/"deadlines"/(inst+".csv")
    if row.get("source") == "additional":
        run = root/"sensitivity"/"runs"/name
        schedule = run/"schedule.csv"
    else:
        run = root/"runs"/variant/name
        folder = root/"schedules" if variant == "full" else root/"ablation_schedules"/variant
        schedule = folder/(name+".csv")
    metrics = replay_schedule(file, due, schedule)
    np.testing.assert_allclose([metrics[k] for k in METRICS], [float(row[k]) for k in METRICS],
                               rtol=1e-11, atol=1e-8)
    w = Workflow(file, due)
    problem = pack(w)
    audit = variant == "full" and not row.get("source")
    with np.load(run/"policy.npz") as archive:
        actor = archive["theta"]
        if (str(archive["variant"]), int(archive["seed"]), str(archive["instance"])) != (variant, seed, inst):
            raise AssertionError(name)
    if audit:
        trained, _ = train(problem, seed, variant, 20)
        np.testing.assert_allclose(actor, trained, rtol=1e-11, atol=1e-12)
    records, _, count, _, events, blocks = episode(problem, actor, VARIANTS[variant], audit)
    recorded = [(w.tindex[r["task_id"]], w.vindex[r["vm_id"]]) for r in read(schedule)]
    np.testing.assert_array_equal(records[:, 1:3], recorded)
    if int(row["scored_pairs"]) != count:
        raise AssertionError(name)
    if audit:
        trace = [[float(r[k]) for k in EVENT_FIELDS] for r in read(run/"decisions.csv")]
        np.testing.assert_allclose(events, trace, rtol=1e-11, atol=1e-9)
        block = np.concatenate(blocks)
        with np.load(run/"all_scores.npz") as f:
            np.testing.assert_array_equal(block[:, :2], f["pair_index"])
            np.testing.assert_allclose(block[:, 2], f["scores"], rtol=1e-11, atol=1e-10)
            np.testing.assert_allclose(block[:, 3:], f["forecast"], rtol=1e-11, atol=1e-9)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("submission"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    root = args.runs
    verify(root)
    rows = read(root/"per_run.csv")
    extra = read(root/"sensitivity"/"per_run.csv")
    if len({(r["instance"], r["seed"]) for r in extra}) != 165:
        raise ValueError("Incomplete seed matrix")
    rows += [r for r in extra if r["source"] == "additional"]
    if len(rows) != 405:
        raise ValueError("Expected 270 main and 135 additional schedules")
    warm()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        completed = list(pool.map(check, [(root, r) for r in rows]))
    print(f"Replayed {len(completed)} schedules and matched their checkpoints. "
          "Retrained 45 primary actors and reconstructed all forecasts and scores.")


if __name__ == "__main__":
    main()
