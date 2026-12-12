"""Replay alignment, group summaries, confidence intervals, and report-ready evidence."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, wilcoxon

from benchmark import Workflow, replay_schedule
from benchmark.batch_validate import evaluation_plan
from scheduler.run import METRICS, write_csv
from scheduler.workflow import ROOT, pack

GROUPS = ("S1", "S2", "S3", "CyberShake", "Inspiral", "Montage")
SHORT = ("M", "E", "C", "L")
COMPARATORS = ("no_future", "fixed", "no_reservation", "untrained", "prior")
LABEL = dict(zip(("full", *COMPARATORS),
                 ("Full actor", "No future", "Fixed weights", "No reservation", "Untrained", "Prior only")))
# DAQ-TORL rows transcribed from the supplied paper's Tables 9 and 10 in native units.
# Synthetic SD was not published in Table 9. It remains blank.
PUBLISHED = {
    "S1": ((131300, 1.363e8, 1447000, 228000), (None,) * 4),
    "S2": ((174000, 2.091e8, 2193000, 131000), (None,) * 4),
    "S3": ((248400, 2.449e8, 2649000, 178000), (None,) * 4),
    "CyberShake": ((575.243, 675000, 6890, 4519), (1.884, 2000, 11, 1636)),
    "Inspiral": ((5454.427, 6502000, 69129, 4373), (18.826, 15000, 23, 1082)),
    "Montage": ((324.622, 369000, 3439, 214), (2.100, 0., 3, 154)),
}
ZERO_TOL = 1e-9
BOOT = 20_000


def read(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def key(row):
    return row["instance"], int(row["seed"])


def span_ci(values, rng):
    if len(values) < 2:
        return None, None
    draw = rng.integers(0, len(values), (BOOT, len(values)))
    return tuple(np.quantile(np.mean(values[draw], axis=1), [0.025, 0.975]))


def raw_pair(baseline, ours, metric, rng):
    base = np.array([float(row[metric]) for row in baseline])
    full = np.array([float(row[metric]) for row in ours])
    diff = base - full
    present = base > ZERO_TOL
    percent = 100. * diff[present] / base[present]
    if np.all(np.abs(diff) <= ZERO_TOL):
        p, effect = 1., 0.
    else:
        diff[np.abs(diff) <= ZERO_TOL] = 0.
        nz = diff[diff != 0]
        rank = rankdata(np.abs(nz))
        effect = float(np.dot(np.sign(nz), rank) / np.sum(rank))
        p = float(wilcoxon(diff, method="auto", alternative="two-sided").pvalue)
    diff_lo, diff_hi = span_ci(diff, rng)
    pct_lo, pct_hi = span_ci(percent, rng)
    return {"metric": metric, "pairs": len(diff), "mean_raw_benefit": float(np.mean(diff)),
            "median_raw_benefit": float(np.median(diff)), "raw_ci_025": diff_lo, "raw_ci_975": diff_hi,
            "percent_pairs": int(present.sum()), "mean_percent_benefit": float(np.mean(percent)) if len(percent) else None,
            "median_percent_benefit": float(np.median(percent)) if len(percent) else None,
            "percent_ci_025": pct_lo, "percent_ci_975": pct_hi, "wilcoxon_p": p, "rank_biserial": effect}


def holm(rows):
    adjusted = 0.
    for rank, row in enumerate(sorted(rows, key=lambda x: x["wilcoxon_p"])):
        adjusted = max(adjusted, min(1., (len(rows) - rank) * row["wilcoxon_p"]))
        row["holm_p"] = adjusted
        row["significant_improvement"] = bool(adjusted < .05 and row["raw_ci_025"] is not None and row["raw_ci_025"] > 0.)
    return rows


def group_summary(entries, name):
    results = []
    for group in GROUPS:
        group_rows = [row for row in entries if row["group"] == group]
        for metric in METRICS:
            x = [float(row[metric]) for row in group_rows]
            results.append({"variant": name, "group": group, "metric": metric, "runs": len(x),
                            "mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)),
                            "median": float(np.median(x)), "minimum": min(x), "maximum": max(x)})
    return results


def paired_by_metric(aligned, base_name, rng):
    ours, baseline = zip(*aligned)
    return holm([{"baseline": base_name, **raw_pair(baseline, ours, metric, rng)} for metric in METRICS])


def verify_full(output, main):
    validated = read(output / "validated_metrics.csv")
    if len(validated) != 45 or {key(x) for x in validated} != {key(x) for x in main}:
        raise ValueError("Expected exactly 45 official replay rows matching full-run records")
    official = {key(row): row for row in validated}
    for row in main:
        np.testing.assert_allclose([float(row[m]) for m in METRICS],
                                   [float(official[key(row)][m]) for m in METRICS], rtol=1e-11, atol=1e-7)


def reference_rows(directory):
    plan = evaluation_plan(ROOT / "data")
    expected = {fname for _, _, _, fname in plan}
    files = {path.name for path in directory.glob("*.csv")}
    if files != expected:
        raise ValueError(f"DAQ-TORL reference names mismatch ({len(expected-files)} missing, {len(files-expected)} extra)")
    return [{"instance": inst.stem, "group": group, "seed": seed,
             **replay_schedule(inst, ROOT / "deadlines" / f"{inst.stem}.csv", directory / fname)}
            for inst, group, seed, fname in plan]


def metric_bounds():
    bounds = {g: [] for g in GROUPS}
    for inst, group, _, _ in evaluation_plan(ROOT / "data"):
        w = Workflow(inst, ROOT / "deadlines" / f"{inst.stem}.csv")
        unit = pack(w)[-1]
        bounds[group].append((*unit[1:4], 0.))
    return {group: np.mean(values, axis=0) for group, values in bounds.items()}


def by_published(groups, bounds):
    ours = {(row["group"], row["metric"]): row for row in groups if row["variant"] == "full"}
    out = []
    for group, (means, sd) in PUBLISHED.items():
        for k, metric in enumerate(METRICS):
            base = means[k]
            summary = ours[group, metric]
            result = summary["mean"]
            floor = float(bounds[group][k])
            out.append({"group": group, "metric": metric, "source_table": 9 if group.startswith("S") else 10,
                        "paper_mean": base, "paper_sd": sd[k], "full_mean": result,
                        "full_sd": summary["sd"], "paper_relative_delta_percent": 100. * (base - result) / base,
                        "nominal_five_percent_cutoff": .95 * base, "nominal_cutoff_met": result < .95 * base,
                        "physical_lower_bound": floor,
                        "best_possible_paper_relative_percent": 100. * (base - floor) / base,
                        "cutoff_conflicts_with_bound": floor >= .95 * base})
    return out


def forecast_summary(output):
    rows = []
    for path in sorted((output / "runs" / "full").glob("*/forecast_diagnostics.csv")):
        rows.extend({"run": path.parent.name, **row} for row in read(path))
    write_csv(output / "forecast_diagnostics.csv", rows)
    signals = (
        ("next_completion", "probe_count", "next_prediction_s", "next_target_s"),
        ("release", "frontier_count", "release_prediction_s", "release_target_s"),
        ("child_finish", "frontier_count", "child_finish_prediction_s", "child_finish_target_s"),
        ("peer_delay", "peer_count", "peer_delay_prediction_s", "peer_delay_observed_s"),
    )
    items = []
    for name, counter, predicted, actual in signals:
        for group in ("all", *GROUPS):
            def in_group(row):
                return group == "all" or row["run"].lower().startswith(group.lower())
            active = [r for r in rows if in_group(r) and int(r[counter]) > 0]
            errors = np.array([float(r[predicted]) - float(r[actual]) for r in active if r[actual] != ""])
            if len(errors):
                items.append({"signal": name, "group": group, "eligible": len(active), "observed": len(errors),
                              "mae_s": float(np.mean(abs(errors))), "median_absolute_error_s": float(np.median(abs(errors))),
                              "signed_bias_s": float(np.mean(errors)), "p90_absolute_error_s": float(np.quantile(abs(errors), .90))})
    write_csv(output / "forecast_summary.csv", items)
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("submission"))
    parser.add_argument("--daq-schedules", type=Path, help="Independently sourced and provenance-verified DAQ-TORL CSV files.")
    args = parser.parse_args()
    output = args.runs
    entries = read(output / "per_run.csv")
    names = ("full", *COMPARATORS)
    expected = {(inst.stem, seed) for inst, _, seed, _ in evaluation_plan(ROOT / "data")}
    by_name = {name: sorted([r for r in entries if r["variant"] == name], key=key) for name in names}
    for name, runs in by_name.items():
        if len(runs) != 45 or {key(row) for row in runs} != expected:
            raise ValueError(f"Invalid confirmatory record set for {name}")
    verify_full(output, by_name["full"])
    groups = [row for method, data in by_name.items() for row in group_summary(data, method)]
    rng = np.random.default_rng(20261125)
    paired = []
    for comparator in COMPARATORS:
        aligned = [(a, b) for a, b in zip(by_name["full"], by_name[comparator])
                   if a["group"] in GROUPS[:3] and key(a) == key(b)]
        paired.extend(paired_by_metric(aligned, comparator, rng))
    official_cells = []
    if args.daq_schedules:
        reference = sorted(reference_rows(args.daq_schedules), key=key)
        write_csv(output / "daq_same_evaluator_metrics.csv", reference)
        reference_groups = group_summary(reference, "daq_same_evaluator")
        groups += reference_groups
        by_method_group = {(row["variant"], row["group"], row["metric"]): row for row in groups}
        for row in reference_groups:
            group, metric, denom = row["group"], row["metric"], row["mean"]
            full = by_method_group["full", group, metric]["mean"]
            pct = 100. * (denom - full) / denom if denom > ZERO_TOL else None
            official_cells.append({"group": group, "metric": metric, "ref_mean": denom,
                                   "full_mean": full, "raw_benefit": denom - full,
                                   "percent_benefit": pct, "strict_5pct": pct is not None and pct > 5.})
        paired.extend(paired_by_metric([(a, b) for a, b in zip(by_name["full"], reference)
                                         if a["group"] in GROUPS[:3] and key(a) == key(b)],
                                       "daq_same_evaluator", rng))
        write_csv(output / "daq_same_evaluator_group_comparison.csv", official_cells)
    write_csv(output / "group_metrics.csv", groups)
    paper = by_published(groups, metric_bounds())
    write_csv(output / "published_daq_torl_comparison.csv", paper)
    write_csv(output / "synthetic_paired_statistics.csv", paired)
    forecasts = forecast_summary(output)
    full = by_name["full"]
    summary = {"group_metrics": groups, "paired_internal": paired, "paper_comparison": paper,
               "forecast": [r for r in forecasts if r["group"] == "all"],
               "runs_all": len(entries), "runs_full": len(full), "validated_decisions": sum(int(r["assignments"]) for r in full),
               "pair_scores_full": sum(int(r["scored_pairs"]) for r in full), "max_pairs": max(int(r["peak_pairs"]) for r in full),
               "full_median_train_s": float(np.median([float(r["training_s"]) for r in full])),
               "median_inference_ms": float(np.median([float(r["inference_ms_per_decision"]) for r in full])),
               "p95_inference_ms": float(np.quantile([float(r["inference_ms_per_decision"]) for r in full], .95)),
               "diagnostic_forks": sum(int(r["diagnostic_forks"]) for r in full),
               "diagnostic_steps": sum(int(r["diagnostic_steps"]) for r in full),
               "min_weight_span": {k: min(float(r[f"weight_{k}_span"]) for r in full) for k in SHORT},
               "max_weight_span": {k: max(float(r[f"weight_{k}_span"]) for r in full) for k in SHORT},
               "full_training_steps": sum(int(r["training_steps"]) for r in full),
               "full_rl_updates": sum(int(r["policy_updates"]) for r in full),
               "all_training_steps": sum(int(r["training_steps"]) for r in entries),
               "verified_reference_available": bool(args.daq_schedules),
               "official_cells": official_cells,
               "nominal_paper_cells_met": sum(r["nominal_cutoff_met"] for r in paper),
               "physical_floor_conflicts": [f"{r['group']} {r['metric']}" for r in paper if r["cutoff_conflicts_with_bound"]]}
    (output / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in {"group_metrics", "paired_internal", "paper_comparison"}}, indent=2))


if __name__ == "__main__":
    main()


