"""Check data integrity, replayed metrics, and the complete final action audit."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from benchmark.batch_validate import evaluation_plan
from .analyze import read, verify_full
from scheduler.workflow import ROOT


def verify(directory):
    manifest = read(ROOT / "DATASET_MANIFEST.csv")
    for row in manifest:
        data = ROOT / "data" / row["file"]
        if hashlib.sha256(data.read_bytes()).hexdigest() != row["sha256"]:
            raise AssertionError(f"Input digest disagrees with course manifest: {data.name}")
    deadlines = read(ROOT / "DEADLINE_MANIFEST.csv")
    if len(manifest) != 33 or len(deadlines) != 33:
        raise AssertionError("Expected 33 workflow and deadline entries")
    for row in deadlines:
        vector = ROOT / "deadlines" / row["file"]
        if hashlib.sha256(vector.read_bytes()).hexdigest() != row["sha256"]:
            raise AssertionError(f"Deadline mismatch for {vector.name}")
    per_run = read(directory / "per_run.csv")
    verify_full(directory, [r for r in per_run if r["variant"] == "full"])
    decisions = scores = 0
    for inst, _, seed, fname in evaluation_plan(ROOT / "data"):
        identifier = Path(fname).stem
        schedule = read(directory / "schedules" / fname)
        path = directory / "runs" / "full" / identifier
        audit = read(path / "decisions.csv")
        if len(schedule) != len(audit):
            raise AssertionError(f"Incomplete decision trace for {identifier}")
        with np.load(path / "all_scores.npz") as f:
            offsets = f["offsets"]
            pair_index = f["pair_index"]
            model_scores = f["scores"]
            forecast = f["forecast"]
            valid = f["physical_mask"]
            vms, tasks = f["vms"], f["tasks"]
            if (len(offsets) != len(audit) + 1 or offsets[0] != 0 or offsets[-1] != len(model_scores)
                    or len(model_scores) != len(pair_index) or len(model_scores) != len(forecast)
                    or len(valid) != len(model_scores) or not np.all(valid)
                    or not np.all(np.isfinite(model_scores)) or not np.all(np.isfinite(forecast))):
                raise AssertionError(f"Invalid scores or forecasts for {identifier}")
            scores += len(model_scores)
            for i, (record, row) in enumerate(zip(schedule, audit)):
                a, b = offsets[i:i+2]
                n = int(float(row["ready_tasks"]))
                m = int(float(row["free_vms"]))
                selected = a + int(float(row["selected_row"]))
                task, vm = pair_index[selected]
                alternatives = pair_index[a:b].reshape(n, m, 2)
                if (int(record["decision_order"]) != i+1
                        or b-a != n*m or b-a != int(float(row["scored_pairs"]))
                        or b-a != int(float(row["feasible_pairs"]))
                        or not a <= selected < b or model_scores[selected] != model_scores[a:b].max()
                        or record["task_id"] != tasks[task] or record["vm_id"] != vms[vm]
                        or row["task_id"] != record["task_id"] or row["vm_id"] != record["vm_id"]
                        or np.any(alternatives[:, :, 0] != alternatives[:, :1, 0])
                        or np.any(alternatives[:, :, 1] != alternatives[:1, :, 1])
                        or len(np.unique(alternatives[:, 0, 0])) != n
                        or len(np.unique(alternatives[0, :, 1])) != m):
                    raise AssertionError(f"Action audit disagrees with schedule at {identifier} event {i+1}")
                weights = np.array([float(row[f"weight_{k}"]) for k in "MECL"])
                if np.any(weights <= 0.) or not np.isclose(weights.sum(), 1.):
                    raise AssertionError(f"Invalid objective weights in {identifier} event {i+1}")
            decisions += len(audit)
    print(f"Verified 33 input and deadline pairs, 45 official metrics rows, {decisions:,} decisions and {scores:,} scores.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("submission"))
    verify(parser.parse_args().runs)


if __name__ == "__main__":
    main()

