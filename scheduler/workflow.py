"""Array representation of the unchanged public benchmark and reproducible dev fixtures."""
from pathlib import Path
import csv
import json
import platform
from collections import deque

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def pack(workflow):
    n, m = len(workflow.tasks), len(workflow.vms)
    mi = np.array([t.mi for t in workflow.tasks])
    throughput = np.array([v.mips for v in workflow.vms])
    run = mi[:, None] / throughput
    deadline = np.array([workflow.deadlines[t] for t in workflow.task_ids])
    idle = np.array([v.idle_w for v in workflow.vms])
    active = np.array([v.active_w for v in workflow.vms])
    revenue = np.array([v.price_cent_per_s for v in workflow.vms])
    surplus = run * (active - idle)
    cost = run * revenue
    ind = [0]
    children = []
    net = []
    degree = np.zeros(n, dtype=np.int64)
    for t in workflow.task_ids:
        for c in workflow.children[t]:
            j = workflow.tindex[c]
            degree[j] += 1
            children.append(j)
            net.append([[workflow.transfer_s(t, c, a, b) for b in workflow.vm_ids] for a in workflow.vm_ids])
        ind.append(len(children))
    order = []
    remaining = degree.copy()
    queue = deque(np.flatnonzero(remaining == 0))
    while queue:
        i = queue.popleft()
        order.append(i)
        for j in children[ind[i]:ind[i + 1]]:
            remaining[j] -= 1
            if remaining[j] == 0:
                queue.append(j)
    best_run = run.min(axis=1)
    tail = best_run.copy()
    for i in reversed(order):
        for j in children[ind[i]:ind[i + 1]]:
            tail[i] = max(tail[i], best_run[i] + tail[j])
    span_floor = max(mi.sum() / throughput.sum(), tail.max())
    unit = np.array([
        max(float(np.median(best_run)), 1e-10),
        max(span_floor, 1e-10),
        max(float(surplus.min(axis=1).sum() + idle.sum() * span_floor), 1e-10),
        max(float(cost.min(axis=1).sum()), 1e-10),
        max(float(deadline.mean()), 1e-10),
    ])
    return (
        run, surplus, cost, deadline, idle.sum(), np.array(ind),
        np.array(children, dtype=np.int64), np.asarray(net).reshape((-1, m, m)),
        degree, tail, unit,
    )


def make_development_cases(directory):
    """Generated in advance, independent of evaluation DAGs and their results."""
    directory.mkdir(parents=True, exist_ok=True)
    for case, n, grain in (("chains", 90, 5), ("joins", 180, 18)):
        rng = np.random.default_rng(151 if case == "chains" else 277)
        tasks = [{"task_id": str(i), "mi": float(rng.integers(35, 150) * 100)} for i in range(n)]
        specs = (("fog", 330, 90, 35, 1.3), ("fog", 515, 132, 54, 2.25),
                 ("cloud", 690, 150, 70, 2.65), ("cloud", 805, 195, 95, 3.1))
        vms = [{"vm_id": f"v{j}", "layer": layer, "mips": speed, "p_active_w": act,
                "p_idle_w": idle, "price_cent_per_s": fee}
               for j, (layer, speed, act, idle, fee) in enumerate(specs)]
        edges = []
        for i in range(grain, n):
            predecessors = {i - grain}
            if case == "joins":
                predecessors.add(i - int(rng.integers(1, grain + 1)))
            for j in sorted(predecessors):
                edges.append({"src": str(j), "dst": str(i), "data_kb": float(rng.integers(50, 18000))})
        instance = directory / f"{case}.json"
        instance.write_text(json.dumps({"scenario": "independent_generated_dev", "tasks": tasks, "vms": vms,
                                         "edges": edges, "net_profile": {"bw_mbps": {"fog_fog": 180,
                                         "cloud_cloud": 600, "fog_cloud": 90}}}), encoding="utf-8")
        due = directory / f"{case}.csv"
        with due.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("task_id", "deadline_s"))
            for i in range(n):
                writer.writerow((i, 20 + (i + 1) * 4.2 + float(rng.integers(0, 22))))
        yield instance, due


def host():
    import numba
    import scipy
    return {"platform": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "numba": numba.__version__, "scipy": scipy.__version__}

