"""Assemble and score the extended-budget cost-floor package.

The primary 20-episode study in submission/ stays untouched. This module combines groups from
one or more extended sweeps (scheduler.run experiment --cost-floor-episodes 10 ...), replays
every schedule with the public evaluator and compares group means with the printed DAQ-TORL
means. Group-to-sweep choices are recorded in sources.csv.

    python -m research.extended --source runs_t03 S1 S2 S3 CyberShake Inspiral \
        --source runs_t11 Montage --output submission/extended_cost_floor
    python -m research.extended --reproduce submission/extended_cost_floor
"""
import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmark import Workflow, replay_schedule
from benchmark.batch_validate import evaluation_plan
from scheduler.run import DEFAULT_OBJECTIVE, METRICS, episode, objective_config, train, write_csv
from scheduler.workflow import ROOT, pack
from .analyze import GROUPS, PUBLISHED, read


def assemble(sources, output):
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory. Found {output}")
    chosen = {}
    for directory, groups in sources:
        for group in groups:
            if group not in GROUPS:
                raise ValueError(f"Unknown group {group}")
            if group in chosen:
                raise ValueError(f"Group {group} has two sources")
            chosen[group] = Path(directory)
    if set(chosen) != set(GROUPS):
        raise ValueError(f"Every group needs one source. Missing {set(GROUPS) - set(chosen)}")
    per_run = {}
    environments = {}
    for directory in set(chosen.values()):
        environments[directory.name] = json.loads((directory / "run_environment.json").read_text())
        for row in read(directory / "per_run.csv"):
            if row["variant"] == "full":
                per_run[(str(directory), row["instance"], int(row["seed"]))] = row
    rows, validated, sources = [], [], []
    for inst, group, seed, name in evaluation_plan(ROOT / "data"):
        directory = chosen[group]
        identifier = f"{inst.stem}__seed{seed}"
        target = output / "runs" / "full" / identifier
        shutil.copytree(directory / "runs" / "full" / identifier, target)
        (output / "schedules").mkdir(parents=True, exist_ok=True)
        shutil.copy2(directory / "schedules" / name, output / "schedules" / name)
        record = per_run[(str(directory), inst.stem, seed)]
        result = replay_schedule(inst, ROOT / "deadlines" / f"{inst.stem}.csv",
                                 output / "schedules" / name)
        np.testing.assert_allclose([result[m] for m in METRICS],
                                   [float(record[m]) for m in METRICS], rtol=1e-11, atol=1e-7)
        rows.append(record)
        validated.append({"instance": inst.stem, "group": group, "seed": seed,
                          **{m: result[m] for m in METRICS}})
        sources.append({"instance": inst.stem, "group": group, "seed": seed,
                        "source": directory.name,
                        "cost_floor_tolerance": record.get("objective_cost_floor_tolerance"),
                        "cost_floor_episodes": record.get("objective_cost_floor_episodes")})
    write_csv(output / "per_run.csv", rows)
    write_csv(output / "validated_metrics.csv", validated)
    write_csv(output / "sources.csv", sources)
    (output / "run_environment.json").write_text(json.dumps(environments, indent=2) + "\n",
                                                 encoding="utf-8")
    comparison = compare(validated)
    write_csv(output / "published_comparison.csv", comparison)
    write_csv(output / "seed_level.csv", seed_level(validated))
    return comparison


def compare(validated):
    out = []
    for group in GROUPS:
        values = np.array([[r[m] for m in METRICS] for r in validated if r["group"] == group])
        means, sds = PUBLISHED[group]
        for k, metric in enumerate(METRICS):
            mean = values[:, k].mean()
            out.append({"group": group, "metric": metric, "paper_mean": means[k],
                        "paper_sd": sds[k], "extended_mean": mean,
                        "extended_sd": values[:, k].std(ddof=1), "runs": len(values),
                        "improvement_percent": 100. * (means[k] - mean) / means[k],
                        "beats_printed_mean": bool(mean < means[k])})
    return out


def seed_level(validated):
    out = []
    for row in validated:
        if row["group"] in ("CyberShake", "Inspiral", "Montage"):
            means = PUBLISHED[row["group"]][0]
            gains = [100. * (means[k] - row[m]) / means[k] for k, m in enumerate(METRICS)]
            out.append({"instance": row["instance"], "group": row["group"], "seed": row["seed"],
                        **{f"{m}_improvement_percent": g for m, g in zip(METRICS, gains)},
                        "beats_all_four": all(g > 0 for g in gains)})
    return out


def reproduce_job(job):
    package, row = job
    inst = row["instance"]
    seed = int(row["seed"])
    w = Workflow(ROOT / "data" / f"{inst}.json", ROOT / "deadlines" / f"{inst}.csv")
    problem = pack(w)
    objective = objective_config(**{k[len("objective_"):]: type(DEFAULT_OBJECTIVE[k[len("objective_"):]])(v)
                                    for k, v in row.items()
                                    if k.startswith("objective_") and v != ""})
    actor, _ = train(problem, seed, "full", (int(row["episodes"]) - objective["cost_floor_episodes"]) // objective["restarts"],
                     objective)
    folder = package / "runs" / "full" / f"{inst}__seed{seed}"
    with np.load(folder / "policy.npz") as archive:
        np.testing.assert_array_equal(actor, archive["theta"])
    records, *_ = episode(problem, actor, 0, False)
    recorded = [(w.tindex[r["task_id"]], w.vindex[r["vm_id"]])
                for r in read(package / "schedules" / f"{inst}__seed{seed}.csv")]
    np.testing.assert_array_equal(records[:, 1:3], recorded)
    return inst, seed


def reproduce(package, workers):
    """Retrain every package actor from its logged objective and compare actor and schedule."""
    rows = read(package / "per_run.csv")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        done = list(pool.map(reproduce_job, [(package, r) for r in rows]))
    print(f"Retrained {len(done)} extended actors; coefficients and schedules match exactly.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", nargs="+", action="append",
                        metavar=("DIRECTORY", "GROUP"),
                        help="an extended sweep directory followed by the groups taken from it")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reproduce", type=Path, metavar="PACKAGE",
                        help="retrain all actors of an assembled package and check them")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.reproduce:
        reproduce(args.reproduce, args.workers)
        return
    if not args.source or not args.output:
        parser.error("--source and --output are required to assemble a package")
    sources = [(Path(entry[0]), entry[1:]) for entry in args.source]
    comparison = assemble(sources, args.output)
    wins = sum(r["beats_printed_mean"] for r in comparison)
    for r in comparison:
        print(f"{r['group']:11s} {r['metric']:16s} {r['improvement_percent']:9.3f}%")
    print(f"{wins} of {len(comparison)} group-metric cells beat the printed DAQ-TORL means")


if __name__ == "__main__":
    main()
