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
from .policy import BASE_D, D, FORECAST_FIELDS, PRIOR, SIGMA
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


# Internal training objective. The defaults reproduce the frozen primary study.
DEFAULT_OBJECTIVE = {"cost_weight": 6., "tardiness_weight": .065,
                     "tardiness_timing": "episodic", "gamma": 1.,
                     "cost_floor_episodes": 0, "cost_floor_tolerance": .03,
                     "cost_floor_lateness": .01, "cost_floor_grid": "surplus", "restarts": 1}
# Extended-budget cost-floor stage: (shift of the price-premium coefficient in every head,
# surplus_capacity_price coefficient in the cost head). Fixed before the official sweep.
COST_FLOOR_GRID = ((0., -20.), (0., -40.), (0., -80.), (0., -160.), (0., -320.),
                   (.5, -20.), (.5, -40.), (.5, -80.), (.5, -160.), (.5, -320.))
# Ablation: the same budget spent only on the existing price-premium coefficient.
COST_FLOOR_GRIDS = {"surplus": COST_FLOOR_GRID,
                    "price_only": tuple((round(.15 * k, 2), 0.) for k in range(1, 11))}
TIMINGS = ("episodic", "assignment", "interval")


def objective_config(**overrides):
    config = {**DEFAULT_OBJECTIVE, **{k: v for k, v in overrides.items() if v is not None}}
    if config["tardiness_timing"] not in TIMINGS:
        raise ValueError(f"tardiness_timing must be one of {TIMINGS}")
    if not 0. < config["gamma"] <= 1.:
        raise ValueError("gamma must lie in (0, 1]")
    if config["cost_weight"] < 0. or config["tardiness_weight"] < 0.:
        raise ValueError("objective weights must be nonnegative")
    if config["cost_floor_grid"] not in COST_FLOOR_GRIDS:
        raise ValueError(f"cost_floor_grid must be one of {tuple(COST_FLOOR_GRIDS)}")
    if not 0 <= config["cost_floor_episodes"] <= len(COST_FLOOR_GRIDS[config["cost_floor_grid"]]):
        raise ValueError(f"cost_floor_episodes must lie in [0, {len(COST_FLOOR_GRID)}]")
    if int(config["restarts"]) != config["restarts"] or config["restarts"] < 1:
        raise ValueError("restarts must be a positive integer")
    config["restarts"] = int(config["restarts"])
    if config["cost_floor_tolerance"] < 0. or config["cost_floor_lateness"] < 0.:
        raise ValueError("cost-floor tolerances must be nonnegative")
    return config


def lateness_signal(records, due):
    """Per-decision tardiness charges for the two reward-timing schemes.

    assignment: decision k is charged the full lateness max(0, F - due) of the task it places.
    interval:   decision k is charged the lateness accrued by all tasks during the simulated
                interval [event_k, event_{k+1}); the first interval starts at time zero and
                the last one ends at the makespan.
    Both sequences sum to the official total task tardiness.
    """
    task = records[:, 1].astype(np.int64)
    finish = records[:, 4]
    assignment = np.maximum(0., finish - due[task])
    late = finish > due[task]
    start = due[task][late]
    stop = finish[late]
    edges = np.append(records[:, 0], finish.max())
    edges[0] = min(edges[0], 0., float(start.min()) if len(start) else 0.)
    edges = np.maximum.accumulate(edges)
    # Accumulated lateness G(x) = sum_i clip(x - due_i, 0, F_i - due_i), evaluated at every edge.
    a = np.sort(start)
    b = np.sort(stop)
    ca = np.concatenate(([0.], np.cumsum(a)))
    cb = np.concatenate(([0.], np.cumsum(b)))
    ka = np.searchsorted(a, edges, side="left")
    kb = np.searchsorted(b, edges, side="left")
    accrued = (ka * edges - ca[ka]) - (kb * edges - cb[kb])
    interval = np.diff(accrued)
    return assignment, interval


def discounted_total(charges, gamma):
    """Discounted charge sum rescaled so that gamma = 1 gives the plain total."""
    if gamma == 1.:
        return float(charges.sum())
    weights = gamma ** np.arange(len(charges))
    return float(len(charges) * (weights @ charges) / weights.sum())


def utility(metrics, unit, objective=DEFAULT_OBJECTIVE, records=None, due=None):
    """Episodic return. Each term is dimensionless and lower outcomes help."""
    m, energy, cost, late = metrics
    if objective["tardiness_timing"] != "episodic":
        assignment, interval = lateness_signal(records, due)
        charges = assignment if objective["tardiness_timing"] == "assignment" else interval
        late = discounted_total(charges, objective["gamma"])
    return -(np.log(m / unit[1]) + np.log(energy / unit[2]) +
             objective["cost_weight"] * np.log(cost / unit[3]) +
             objective["tardiness_weight"] * np.log1p(late / unit[1]))


def train(problem, seed, name, epochs, objective=DEFAULT_OBJECTIVE):
    """Symmetric parameter-exploring policy gradients with a training checkpoint."""
    rng = np.random.default_rng(seed)
    n = len(problem[0])
    variant = VARIANTS[name]
    if name == "untrained":
        return rng.normal(0., .02, (4, BASE_D)), []
    if name == "prior":
        return PRIOR.copy(), []
    if epochs < 4 or epochs % 2:
        raise ValueError("Use an even budget of at least four episodes")
    logs = []
    best = -np.inf
    restarts = objective.get("restarts", 1)
    for restart in range(restarts):
        # Restart 0 is the ordinary run. Later restarts use independent child streams.
        stream = rng if restart == 0 else np.random.default_rng([seed, restart])
        score, theta, index = explore(problem, stream, variant, epochs, objective, logs,
                                      restart if restarts > 1 else None)
        if score > best:
            best, checkpoint, best_index = score, theta, index
    if objective["cost_floor_episodes"]:
        checkpoint, best_index = cost_floor(problem, variant, checkpoint, logs, best_index,
                                            objective)
    logs[best_index]["checkpoint"] = True
    return checkpoint, logs


def explore(problem, rng, variant, epochs, objective, logs, restart):
    """One antithetic parameter-exploration run. Returns its best return after the first pair."""
    n = len(problem[0])
    center = PRIOR.copy()
    best = -np.inf
    for k in range(epochs // 2):
        noise = rng.normal(size=center.shape)
        sigma = SIGMA * (1. - k / epochs)
        returns = []
        for sign in (1, -1):
            start = time.perf_counter()
            theta = center + sign * sigma * noise
            records, metric, coverage, peak, _, _ = episode(problem, theta, variant, False)
            reward = utility(metric, problem[-1], objective, records, problem[3])
            returns.append(reward)
            if k > 0 and reward > best:
                best, checkpoint, best_index = reward, theta, len(logs)
            logs.append({"episode": len(logs)+1, **dict(zip(METRICS, metric)),
                         "return": reward, "simulator_steps": n, "scored_pairs": coverage,
                         "max_pairs": peak, "rollout_steps": 0, "policy_gradient_updates": 0,
                         "update_norm": 0., "checkpoint": False,
                         "episode_wall_s": time.perf_counter() - start,
                         **({} if restart is None else {"restart": restart})})
        # Precondition the symmetric score-function gradient by diagonal variance.
        gain = np.tanh((returns[0] - returns[1]) / .015)
        step = .38 * gain * sigma * noise
        center += step
        logs[-1].update(policy_gradient_updates=1, update_norm=float(np.linalg.norm(step)),
                        episode_wall_s=time.perf_counter() - start)
    return best, checkpoint, best_index


def cost_floor(problem, variant, checkpoint, logs, best_index, objective):
    """Extra episodes that lower cost within declared limits around the trained checkpoint.

    Each episode evaluates one fixed grid point. The candidate is admissible when makespan
    and energy stay within (1 + tolerance) of the checkpoint and the extra total tardiness
    stays below cost_floor_lateness times the sum of task due dates. The cheapest
    admissible episode, or the checkpoint itself, becomes the frozen actor.
    """
    n = len(problem[0])
    due_sum = float(problem[3].sum())
    base = np.array([logs[best_index][m] for m in METRICS])
    tolerance = objective["cost_floor_tolerance"]
    best_cost = base[2]
    selected = (checkpoint, best_index)
    grid = COST_FLOOR_GRIDS[objective.get("cost_floor_grid", "surplus")]
    for shift, surplus in grid[:objective["cost_floor_episodes"]]:
        start = time.perf_counter()
        theta = np.zeros((4, D))
        theta[:, :checkpoint.shape[1]] = checkpoint
        theta[:, 11] += shift
        theta[2, BASE_D] = surplus
        _, metric, coverage, peak, _, _ = episode(problem, theta, variant, False)
        metric = np.asarray(metric)
        admissible = (metric[0] <= base[0] * (1. + tolerance)
                      and metric[1] <= base[1] * (1. + tolerance)
                      and metric[3] - base[3] <= objective["cost_floor_lateness"] * due_sum)
        if admissible and metric[2] < best_cost:
            best_cost = metric[2]
            selected = (theta, len(logs))
        logs.append({"episode": len(logs) + 1, **dict(zip(METRICS, metric)),
                     "return": -float(np.log(metric[2] / base[2])) if admissible else -np.inf,
                     "simulator_steps": n, "scored_pairs": coverage, "max_pairs": peak,
                     "rollout_steps": 0, "policy_gradient_updates": 0, "update_norm": 0.,
                     "checkpoint": False, "episode_wall_s": time.perf_counter() - start})
    return selected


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
    inst, due, group, seed, name, result_root, epochs = job[:7]
    objective = job[7] if len(job) > 7 else DEFAULT_OBJECTIVE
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
    theta, epochs_log = train(problem, seed, name, epochs, objective)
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
              **{f"objective_{k}": v for k, v in objective.items()},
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
    objective = objective_config(cost_weight=args.cost_weight, tardiness_weight=args.tardiness_weight,
                                 tardiness_timing=args.tardiness_timing, gamma=args.gamma,
                                 cost_floor_episodes=args.cost_floor_episodes,
                                 cost_floor_tolerance=args.cost_floor_tolerance,
                                 cost_floor_lateness=args.cost_floor_lateness,
                                 cost_floor_grid=args.cost_floor_grid, restarts=args.restarts)
    jobs = [(inst, due, group, seed, name, args.output, args.episodes, objective)
            for name in args.variants for inst, due, group, seed in plan]
    config = {**host(), "cpu": os.environ.get("PROCESSOR_IDENTIFIER", ""),
              "workers": args.workers, "episodes": args.episodes, "variants": args.variants,
              "development": args.dev, "planned_runs": len(jobs), "objective": objective}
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
    run.add_argument("--cost-weight", type=float, help="return coefficient on log cost (default 6)")
    run.add_argument("--tardiness-weight", type=float, help="return coefficient on log1p tardiness (default .065)")
    run.add_argument("--tardiness-timing", choices=TIMINGS,
                     help="episodic total (default), full lateness at assignment, or interval accrual")
    run.add_argument("--gamma", type=float, help="per-decision discount for timed tardiness charges")
    run.add_argument("--cost-floor-episodes", type=int,
                     help="extra cost-floor episodes after the ES budget (0 disables, at most 10)")
    run.add_argument("--restarts", type=int,
                     help="independent training runs per instance; the best training return is kept")
    run.add_argument("--cost-floor-grid", choices=("surplus", "price_only"),
                     help="surplus: the declared grid (default); price_only: ablation without the new input")
    run.add_argument("--cost-floor-tolerance", type=float,
                     help="allowed relative makespan and energy increase in the cost-floor stage")
    run.add_argument("--cost-floor-lateness", type=float,
                     help="allowed extra tardiness as a fraction of the summed due dates")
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

