"""Out-of-sample check of the frozen cost-floor rule on freshly generated DAGs.

The generator, its seed, the DAG list and the comparison were fixed before any fresh run.
Each fresh DAG copies the VM set and network profile of one released synthetic input and
draws a new random topology with the same size, MI range, out-degree scale and transfer
range as its group. Due dates follow the course rule: a deterministic minimum-EFT reference
schedule F_ref gives due = F_ref + max(0.1 F_ref, 1e-9).

Three arms are trained with seed 42 on every fresh DAG:
  primary     20 episodes, frozen primary configuration
  price_only  20 + 10 cost-floor episodes on the price-premium coefficient only
  cost_floor  20 + 10 cost-floor episodes with surplus_capacity_price, 3% tolerance
There is no published reference for these DAGs, so the question is only whether the rule
lowers cost against its own 20-episode checkpoint and how much makespan and energy it spends.

    python -m research.fresh_graphs --output submission/extended_cost_floor/fresh --workers 4
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmark import EventDrivenEnv, Workflow, replay_schedule
from scheduler.run import METRICS, episode, objective_config, official, train, warm, write_csv
from scheduler.workflow import ROOT, pack
from .analyze import holm, raw_pair

SEED = 20261215
# (group, released input that lends its VMs and network, tasks, transfer KB range)
SOURCES = [("S1", f"s1_big_tasks500_vms5_ccr1p0_rep{k}", 500, (650., 2000.)) for k in (1, 4, 7, 10)] + \
          [("S2", f"s2_big_tasks750_vms7_ccr1p0_rep{k}", 750, (650., 2000.)) for k in (2, 5, 8, 10)] + \
          [("S3", f"s3_big_tasks1000_vms5_ccr10p0_rep{k}", 1000, (6600., 20000.)) for k in (3, 6, 9, 10)]
ARMS = {"primary": dict(),
        "price_only": dict(cost_floor_episodes=10, cost_floor_tolerance=.03, cost_floor_grid="price_only"),
        "cost_floor": dict(cost_floor_episodes=10, cost_floor_tolerance=.03)}


def write_deadlines(path, task_ids, values):
    with path.open("w", newline="", encoding="utf-8") as stream:
        out = csv.writer(stream)
        out.writerow(("task_id", "deadline_s"))
        for task, value in zip(task_ids, values):
            out.writerow((task, repr(float(value))))


def generate(directory, index, group, source, n, kb_range, seed=SEED, prefix="fresh"):
    rng = np.random.default_rng(seed + index)
    base = json.loads((ROOT / "data" / f"{source}.json").read_text(encoding="utf-8"))
    tasks = [{"task_id": f"F{i + 1}", "mi": float(rng.uniform(5e6, 15e6))} for i in range(n)]
    roots = int(rng.integers(12, 22))
    edges = set()
    for i in range(roots, n):
        parents = 1 + rng.binomial(2, .25)
        window = max(roots, int(.15 * i))
        for _ in range(parents):
            edges.add((int(rng.integers(max(0, i - window), i)), i))
    edge_rows = [{"src": f"F{a + 1}", "dst": f"F{b + 1}", "data_kb": float(rng.uniform(*kb_range))}
                 for a, b in sorted(edges)]
    name = f"{prefix}_{group.lower()}_{index:02d}"
    instance = directory / f"{name}.json"
    instance.write_text(json.dumps({"scenario": "fresh_generated_check", "source_vms": source,
                                    "generator_seed": seed + index, "n_tasks": n,
                                    "vms": base["vms"], "net_profile": base["net_profile"],
                                    "tasks": tasks, "edges": edge_rows}), encoding="utf-8")
    due = directory / f"{name}.csv"
    ids = [t["task_id"] for t in tasks]
    write_deadlines(due, ids, [1.] * n)  # placeholder, replaced below
    env = EventDrivenEnv(Workflow(instance, due))
    while not env.done:
        best = min(env.observe()["candidates"], key=lambda c: c["eft_s"])
        env.step(best["task_id"], best["vm_id"])
    finish = [env.finish[t] for t in ids]
    write_deadlines(due, ids, [f + max(.1 * f, 1e-9) for f in finish])
    return name, group, instance, due


def fit(job):
    name, group, instance, due, arm, root = job
    w = Workflow(instance, due)
    problem = pack(w)
    actor, _ = train(problem, 42, "full", 20, objective_config(**ARMS[arm]))
    records, totals, _, _, events, blocks = episode(problem, actor, 0, True)
    env = official(w, records, events, blocks)
    schedule = root / "schedules" / arm / f"{name}__seed42.csv"
    schedule.parent.mkdir(parents=True, exist_ok=True)
    env.write_schedule(schedule)
    result = replay_schedule(instance, due, schedule)
    np.testing.assert_allclose(totals, [result[m] for m in METRICS])
    return {"instance": name, "group": group, "seed": 42, "variant": arm,
            **{m: result[m] for m in METRICS}, "due_sum_s": float(problem[3].sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    inputs = args.output / "inputs"
    inputs.mkdir(parents=True, exist_ok=False)
    cases = [generate(inputs, k + 1, *spec) for k, spec in enumerate(SOURCES)]
    warm()
    jobs = [(*case, arm, args.output) for case in cases for arm in ARMS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(fit, jobs))
    write_csv(args.output / "per_run.csv", rows)
    by = {(r["instance"], r["variant"]): r for r in rows}
    names = [c[0] for c in cases]
    rng = np.random.default_rng(SEED)
    paired = []
    for comparator in ("primary", "price_only"):
        paired += holm([{"comparator": comparator,
                         **raw_pair([by[n, comparator] for n in names],
                                    [by[n, "cost_floor"] for n in names], m, rng)} for m in METRICS])
    write_csv(args.output / "paired.csv", paired)
    detail = []
    for n in names:
        a, b = by[n, "primary"], by[n, "cost_floor"]
        detail.append({"instance": n, "group": a["group"],
                       **{f"{m}_change_percent": 100. * (float(b[m]) - float(a[m])) / float(a[m])
                          if float(a[m]) else None for m in METRICS[:3]},
                       "tardiness_change_s": float(b[METRICS[3]]) - float(a[METRICS[3]]),
                       "cost_lower": float(b["cost_cents"]) < float(a["cost_cents"])})
    write_csv(args.output / "cost_floor_vs_primary.csv", detail)
    for r in paired:
        print(f"{r['comparator']:10s} {r['metric']:16s} mean {r['mean_percent_benefit']:8.3f}%  "
              f"CI [{r['percent_ci_025']:.3f}, {r['percent_ci_975']:.3f}]  Holm p {r['holm_p']:.4g}")
    print(f"cost lower than primary on {sum(d['cost_lower'] for d in detail)} of {len(detail)} fresh DAGs")


if __name__ == "__main__":
    main()
