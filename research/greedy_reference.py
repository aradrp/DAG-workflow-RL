"""Deterministic minimum-EFT scheduler on the released inputs, as a reading aid for tardiness.

    python -m research.greedy_reference --output submission/greedy_reference.csv

The supplied due dates equal a minimum-EFT reference schedule plus 10%. This script replays that
greedy rule through the public simulator. It is a reference only: no result of it enters training,
selection or any submitted schedule.
"""
import argparse
from pathlib import Path

from benchmark import EventDrivenEnv, Workflow
from benchmark.batch_validate import evaluation_plan
from scheduler.run import METRICS, write_csv
from scheduler.workflow import ROOT
from .analyze import GROUPS, PUBLISHED


def greedy(instance, deadlines):
    env = EventDrivenEnv(Workflow(instance, deadlines))
    state = env.observe()
    while not state["done"]:
        best = min(state["candidates"], key=lambda p: p["eft_s"])
        state = env.step(best["task_id"], best["vm_id"])
    return env.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("submission/greedy_reference.csv"))
    args = parser.parse_args()
    inputs = {inst: group for inst, group, _, _ in evaluation_plan(ROOT / "data")}
    rows = []
    for inst, group in inputs.items():
        result = greedy(inst, ROOT / "deadlines" / f"{inst.stem}.csv")
        rows.append({"instance": inst.stem, "group": group, **{m: result[m] for m in METRICS}})
    write_csv(args.output, rows)
    print("Percent below the published mean (M, E, C, L):")
    for group in GROUPS:
        mine = [r for r in rows if r["group"] == group]
        gains = [100. * (1. - sum(r[m] for r in mine) / len(mine) / reference)
                 for m, reference in zip(METRICS, PUBLISHED[group][0])]
        print(f"{group:11s}", "  ".join(f"{g:+8.3f}" for g in gains))


if __name__ == "__main__":
    main()
