"""Optimistic capacity bounds for simultaneous group improvements."""
import argparse
import numpy as np
from pathlib import Path
from scipy.optimize import linprog

from .analyze import GROUPS, PUBLISHED, ROOT, evaluation_plan, Workflow, write_csv


def relaxation(workflows, reference):
    """Variables are VM busy seconds, individual horizons and a common ratio.

    Forget order, transfers, non-idling and integrality. Every real schedule is
    feasible here, so minimizing the largest group-mean ratio gives a floor.
    """
    n = len(workflows)
    dim = sum(1 + len(w.vms) for w in workflows) + 1
    loads = np.zeros((n, dim))
    totals = np.zeros((3, dim))
    constraints = []
    i = 0
    for k, w in enumerate(workflows):
        loads[k, i:i+len(w.vms)] = np.array([v.mips for v in w.vms]) / sum(t.mi for t in w.tasks)
        end = i + len(w.vms)
        totals[0, end] = 1.
        totals[1, end] = sum(v.idle_w for v in w.vms)
        for v in w.vms:
            totals[1, i] = v.active_w - v.idle_w
            totals[2, i] = v.price_cent_per_s
            row = np.zeros(dim)
            row[i], row[end] = 1., -1.
            constraints.append(row)
            i += 1
        i += 1
    ratios = totals / (n * np.array(reference[:3])[:, None])
    ratios[:, -1] = -1.
    constraints.extend(ratios)
    obj = np.zeros(dim)
    obj[-1] = 1.
    fit = linprog(obj, A_ub=constraints, b_ub=np.zeros(len(constraints)),
                  A_eq=loads, b_eq=np.ones(n), method="highs",
                  options={"dual_feasibility_tolerance": 1e-10, "primal_feasibility_tolerance": 1e-10})
    if not fit.success:
        raise RuntimeError(fit.message)
    # Independently reconstruct a dual certificate from the nonnegative
    # weights on the three ratios. For each workflow the cheapest unconstrained
    # energy/price/time mixture is a prefix sorted by marginal penalty per MI.
    mix = -fit.ineqlin.marginals[-3:]
    mix = np.maximum(mix, 0.) / np.maximum(mix, 0.).sum()
    a, b, c = mix / reference[:3]
    floor = 0.
    for w in workflows:
        fixed = a + b * sum(v.idle_w for v in w.vms)
        increments = [(b*(v.active_w-v.idle_w)+c*v.price_cent_per_s, v.mips) for v in w.vms]
        ordered = sorted(increments, key=lambda x: x[0]/x[1])
        charge, speed = np.cumsum(ordered, axis=0).T
        floor += sum(t.mi for t in w.tasks) * np.min((fixed+charge)/speed) / n
    np.testing.assert_allclose(fit.fun, floor, atol=1e-7)
    return dict(weight_M=mix[0], weight_E=mix[1], weight_C=mix[2],
                ratio_floor=floor, simultaneous_gain_ceiling_pct=100*(1-floor),
                excludes_strict_five=bool(floor >= .95))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("submission"))
    args = p.parse_args()
    rows = []
    for group in GROUPS:
        files = sorted({f for f, g, _, _ in evaluation_plan(ROOT / "data") if g == group})
        workflows = [Workflow(f, ROOT/"deadlines"/(f.stem+".csv")) for f in files]
        rows.append(dict(group=group, **relaxation(workflows, PUBLISHED[group][0])))
    write_csv(args.runs / "joint_bounds.csv", rows)


if __name__ == "__main__":
    main()
