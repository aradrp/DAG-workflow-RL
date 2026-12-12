"""Run, export, audit and reproduce the instance-specific experiments."""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from benchmark import EventDrivenEnv, Workflow
from benchmark.batch_validate import evaluation_plan
from .engine import VARIANTS, episode
from .policy import D, FORECAST_FIELDS, PRIOR, SIGMA
from .workflow import ROOT, host, make_development_cases, pack

METRICS = ("makespan_s", "energy_j", "cost_cents", "sla_tardiness_s")
EVENT_FIELDS = ("event_s", "ready_tasks", "free_vms", "feasible_pairs", "scored_pairs",
                "selected_row", "selected_task_index", "selected_vm_index", "weight_M",
                "weight_E", "weight_C", "weight_L", "completed_tasks", "selected_start_s",
                "selected_finish_s")


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def utility(metrics, unit):
    """Episodic return. Each term is dimensionless and lower outcomes help."""
    m, energy, cost, late = metrics
    return -(np.log(m / unit[1]) + np.log(energy / unit[2]) +
             6. * np.log(cost / unit[3]) + .065 * np.log1p(late / unit[1]))


def train(problem, seed, name, epochs):
    """Symmetric parameter-exploring policy gradients with a training checkpoint."""
    rng = np.random.default_rng(seed)
    n = len(problem[0])
    variant = VARIANTS[name]
    if name == "untrained":
        return rng.normal(0., .02, (4, D)), []
    if name == "prior":
        return PRIOR.copy(), []
    if epochs < 4 or epochs % 2:
        raise ValueError("Use an even budget of at least four episodes")
    center = PRIOR.copy()
    logs = []
    best = -np.inf
    for k in range(epochs // 2):
        noise = rng.normal(size=center.shape)
        sigma = SIGMA * (1. - k / epochs)
        returns = []
        for sign in (1, -1):
            start = time.perf_counter()
            theta = center + sign * sigma * noise
            _, metric, coverage, peak, _, _ = episode(problem, theta, variant, False)
            reward = utility(metric, problem[-1])
            returns.append(reward)
            if k > 0 and reward > best:
                best, checkpoint, best_index = reward, theta, len(logs)
            logs.append({"episode": len(logs)+1, **dict(zip(METRICS, metric)),
                         "return": reward, "simulator_steps": n, "scored_pairs": coverage,
                         "max_pairs": peak, "rollout_steps": 0, "policy_gradient_updates": 0,
                         "update_norm": 0., "checkpoint": False,
                         "episode_wall_s": time.perf_counter() - start})
        # Precondition the symmetric score-function gradient by diagonal variance.
        gain = np.tanh((returns[0] - returns[1]) / .015)
        step = .38 * gain * sigma * noise
        center += step
        logs[-1].update(policy_gradient_updates=1, update_norm=float(np.linalg.norm(step)),
                        episode_wall_s=time.perf_counter() - start)
    logs[best_index]["checkpoint"] = True
    return checkpoint, logs


def official(workflow, records, events, traced):
    """Drive the unchanged public environment through every argmax transition."""
    env = EventDrivenEnv(workflow)
    state = env.observe()
    for index, (event, task_id, vm_id, start, finish) in enumerate(records):
        t = workflow.task_ids[int(task_id)]
        v = workflow.vm_ids[int(vm_id)]
        if len(events):
            row = events[index]
            options = traced[index]
            candidates = state["candidates"]
            if len(candidates) != int(row[3]) or len(options) != int(row[4]):
                raise AssertionError(f"Full action coverage mismatch at decision {index + 1}")
            for candidate, option in zip(candidates, options):
                if (workflow.tindex[candidate["task_id"]] != option[0]
                        or workflow.vindex[candidate["vm_id"]] != option[1]):
                    raise AssertionError(f"Candidate mismatch at decision {index + 1}")
            choice = int(row[5])
            if options[choice, 2] < options[:, 2].max() or tuple(options[choice, :2]) != (task_id, vm_id):
                raise AssertionError(f"Learned argmax mismatch at decision {index + 1}")
        state = env.step(t, v)
        valid = env.decisions[-1]
        if not np.allclose((event, start, finish),
                           (valid["event_s"], valid["start_s"], valid["finish_s"]),
                           rtol=1e-11, atol=1e-8):
            raise AssertionError(f"Accelerated/public timing mismatch at decision {index + 1}")
    return env


def export_trace(directory, workflow, events, blocks):
    offsets = np.zeros(len(events) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(events[:, 4], dtype=np.int64)
    pair = np.concatenate(list(blocks))
    np.savez_compressed(directory / "all_scores.npz", offsets=offsets,
                        pair_index=pair[:, :2].astype(np.int32), scores=pair[:, 2],
                        forecast=pair[:, 3:], forecast_fields=np.array(FORECAST_FIELDS),
                        tasks=np.array(workflow.task_ids), vms=np.array(workflow.vm_ids),
                        physical_mask=np.ones(len(pair), dtype=bool))
    write_csv(directory / "decisions.csv", [
        {"decision_order": k + 1, **dict(zip(EVENT_FIELDS, row)),
         "task_id": workflow.task_ids[int(row[6])], "vm_id": workflow.vm_ids[int(row[7])]}
        for k, row in enumerate(events)])


def run_job(job):
    inst, due, group, seed, name, result_root, epochs = job
    identifier = f"{inst.stem}__seed{seed}"
    folder = result_root / "runs" / name / identifier
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "summary.json"
    if saved.exists():
        raise FileExistsError(f"Use a fresh output directory. Found {saved}")
    wall_start = time.perf_counter()
    w = Workflow(inst, due)
    problem = pack(w)
    train_start = time.perf_counter()
    theta, epochs_log = train(problem, seed, name, epochs)
    training_s = time.perf_counter() - train_start
    write_csv(folder / "training.csv", epochs_log)
    np.savez_compressed(folder / "policy.npz", theta=theta,
                        variant=np.array(name), seed=np.array(seed), instance=np.array(inst.stem))
    stamp = time.perf_counter()
    inspect_all = name == "full"
    records, totals, score_count, peak, events, traced = episode(
        problem, theta, VARIANTS[name], inspect_all)
    inference_s = time.perf_counter() - stamp
    if epochs_log:
        selected = next(row for row in epochs_log if row["checkpoint"])
        np.testing.assert_allclose(totals, [selected[m] for m in METRICS])
    stamp = time.perf_counter()
    env = official(w, records, events, traced)
    official_s = time.perf_counter() - stamp
    observed = env.result()
    np.testing.assert_allclose(totals, [observed[k] for k in METRICS], rtol=1e-11, atol=1e-7)
    schedule_dir = result_root / "schedules" if inspect_all else result_root / "ablation_schedules" / name
    schedule_dir.mkdir(parents=True, exist_ok=True)
    env.write_schedule(schedule_dir / f"{identifier}.csv")
    fork_steps = 0
    fork_calls = 0
    forecast_s = 0.
    if inspect_all:
        export_trace(folder, w, events, traced)
        from .calibration import diagnose
        stamp = time.perf_counter()
        cal, fork_calls, fork_steps = diagnose(w, events, traced, problem[-1][0])
        forecast_s = time.perf_counter() - stamp
        write_csv(folder / "forecast_diagnostics.csv", cal)
    report = {"instance": inst.stem, "group": group, "seed": seed, "variant": name, **observed,
              "episodes": len(epochs_log), "training_steps": len(epochs_log) * len(w.tasks),
              "policy_updates": sum(r["policy_gradient_updates"] for r in epochs_log),
              "training_s": training_s,
              "inference_s": inference_s, "inference_ms_per_decision": 1000. * inference_s / len(w.tasks),
              "official_replay_s": official_s, "diagnostics_wall_s": forecast_s,
              "rollout_steps_in_policy": 0, "diagnostic_forks": fork_calls,
              "diagnostic_steps": fork_steps, "scored_pairs": score_count, "peak_pairs": peak,
              "model_parameter_count": theta.size, "model_bytes": theta.nbytes,
              "weight_M_span": float(np.ptp(events[:, 8])) if inspect_all else None,
              "weight_E_span": float(np.ptp(events[:, 9])) if inspect_all else None,
              "weight_C_span": float(np.ptp(events[:, 10])) if inspect_all else None,
              "weight_L_span": float(np.ptp(events[:, 11])) if inspect_all else None,
              "wall_s": time.perf_counter() - wall_start}
    temp = saved.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(saved)
    return report


def infer(args):
    w = Workflow(args.instance, args.deadlines)
    with np.load(args.policy) as file:
        name = str(file["variant"])
        if str(file["instance"]) != Path(args.instance).stem:
            raise ValueError("Checkpoint belongs to a different workflow")
        records, _, _, _, events, traced = episode(pack(w), file["theta"], VARIANTS[name], bool(args.audit))
    env = official(w, records, events, traced)
    args.schedule.parent.mkdir(parents=True, exist_ok=True)
    env.write_schedule(args.schedule)
    if args.audit:
        args.audit.mkdir(parents=True, exist_ok=True)
        export_trace(args.audit, w, events, traced)
    print(json.dumps(env.result(), indent=2))


def warm():
    for inst, due in make_development_cases(ROOT / "dev_data"):
        case = pack(Workflow(inst, due))
        episode(case, PRIOR.copy(), 0, False)
        break


def experiment(args):
    if (args.output / "runs").exists():
        raise FileExistsError("Use a fresh output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.dev:
        plan = [(inst, due, "development", 42) for inst, due in make_development_cases(ROOT / "dev_data")]
    else:
        plan = [(inst, ROOT / "deadlines" / f"{inst.stem}.csv", group, seed)
                for inst, group, seed, _ in evaluation_plan(ROOT / "data")]
    if args.group:
        plan = [entry for entry in plan if entry[2] == args.group]
    if args.limit:
        plan = plan[:args.limit]
    if not plan:
        raise ValueError("No workflow matches the requested run plan")
    jobs = [(inst, due, group, seed, name, args.output, args.episodes)
            for name in args.variants for inst, due, group, seed in plan]
    config = {**host(), "cpu": os.environ.get("PROCESSOR_IDENTIFIER", ""),
              "workers": args.workers, "episodes": args.episodes, "variants": args.variants,
              "development": args.dev, "planned_runs": len(jobs)}
    (args.output / "run_environment.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    warm()
    start = time.perf_counter()
    summaries = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_job, job) for job in jobs]
        for f in as_completed(futures):
            result = f.result()
            summaries.append(result)
            print(f"{len(summaries):3d}/{len(jobs)} {result['variant']:14s} "
                  f"{result['instance']} seed={result['seed']} "
                  f"M={result['makespan_s']:.3f} L={result['sla_tardiness_s']:.3f} "
                  f"train={result['training_s']:.2f}s", flush=True)
    summaries = sorted(summaries, key=lambda row: (row["variant"], row["instance"], row["seed"]))
    write_csv(args.output / "per_run.csv", summaries)
    (args.output / "batch_timing.json").write_text(json.dumps(
        {"batch_wall_s_excluding_warmup": time.perf_counter() - start, "jobs": len(jobs)},
        indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("experiment")
    run.add_argument("--output", type=Path, default=Path("submission"))
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--episodes", type=int, default=20)
    run.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    run.add_argument("--dev", action="store_true")
    run.add_argument("--group")
    run.add_argument("--limit", type=int)
    fixed = commands.add_parser("infer")
    fixed.add_argument("--instance", type=Path, required=True)
    fixed.add_argument("--deadlines", type=Path, required=True)
    fixed.add_argument("--policy", type=Path, required=True)
    fixed.add_argument("--schedule", type=Path, required=True)
    fixed.add_argument("--audit", type=Path)
    args = parser.parse_args()
    if args.command == "infer":
        infer(args)
    else:
        if args.episodes < 1 or args.workers < 1 or (args.limit is not None and args.limit < 1):
            parser.error("budgets, workers and limits must be positive")
        experiment(args)


if __name__ == "__main__":
    main()

