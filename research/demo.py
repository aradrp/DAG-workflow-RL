"""Generate a portable defense demo using selected frames from the complete audit."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np

from .analyze import GROUPS, METRICS, read

CASES = {
    "S1 synthetic, repeat 1": "s1_big_tasks500_vms5_ccr1p0_rep1__seed42",
    "S2 synthetic, repeat 1": "s2_big_tasks750_vms7_ccr1p0_rep1__seed42",
    "S3 synthetic, repeat 1": "s3_big_tasks1000_vms5_ccr10p0_rep1__seed42",
    "Inspiral, seed 42": "Inspiral_1000__seed42",
    "CyberShake, seed 42": "CyberShake_1000__seed42",
    "Montage, seed 42": "Montage_1000__seed42",
}


def make(root, dest):
    result = json.loads((root / "analysis_summary.json").read_text(encoding="utf-8"))
    runs = []
    for title, case in CASES.items():
        path = root / "runs" / "full" / case
        decisions = read(path / "decisions.csv")
        def most(field):
            return int(np.argmax([float(row[field]) for row in decisions]))
        indexes = sorted({0, 1, len(decisions)//4, len(decisions)//2, 3*len(decisions)//4,
                          most("feasible_pairs"), most("weight_L"), len(decisions)-1})
        frames = []
        with np.load(path / "all_scores.npz") as audit:
            for i in indexes:
                p, q = audit["offsets"][i:i+2]
                pairs = audit["pair_index"][p:q]
                scores = audit["scores"][p:q]
                forecast = audit["forecast"][p:q]
                event = decisions[i]
                chosen = int(float(event["selected_row"]))
                candidates = [[str(audit["tasks"][a]), str(audit["vms"][b]), float(scores[k]),
                               float(forecast[k, 1]), float(forecast[k, 5]), int(forecast[k, 0]),
                               int(forecast[k, 4]), k == chosen, float(forecast[k, 10]), float(forecast[k, 9])]
                              for k, (a, b) in enumerate(pairs)]
                candidates.sort(key=lambda pair: (-pair[2], not pair[7]))
                frames.append({"step": i+1, "simTime": float(event["event_s"]),
                               "ready": int(float(event["ready_tasks"])),
                               "free": int(float(event["free_vms"])),
                               "weights": [float(event["weight_" + k]) for k in "MECL"],
                               "label": "Peak coverage" if i == most("feasible_pairs") else (
                                   "Peak tardiness weight" if i == most("weight_L") else ""),
                               "candidates": candidates})
        runs.append({"label": title, "frames": frames})
    grid = []
    comparison = {(row["group"], row["metric"]): row for row in result["paper_comparison"]}
    for group in GROUPS:
        grid.append([group, *[comparison[group, key]["paper_relative_delta_percent"] for key in METRICS]])
    payload = {"runs": runs, "paperRelative": grid, "decisions": result["validated_decisions"],
               "pairs": result["pair_scores_full"], "overallRuns": result["runs_all"],
               "cells": result["nominal_paper_cells_met"]}
    template = (Path(__file__).with_name("demo_template.html")).read_text(encoding="utf-8")
    chart = base64.b64encode((root / "figures" / "tardiness_ablation.png").read_bytes()).decode("ascii")
    output = template.replace("__EVIDENCE_JSON__", json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c"))
    output = output.replace("__ABLATION_PNG__", chart)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(output, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("submission"))
    parser.add_argument("--output", type=Path, default=Path("docs/defense_demo.html"))
    args = parser.parse_args()
    make(args.runs, args.output)


if __name__ == "__main__":
    main()

