"""Event-driven array simulator for a sampled or frozen actor."""
import numpy as np
from numba import njit

from .policy import D, score_frame, squash

EPS = 1e-9
VARIANTS = {"full": 0, "no_future": 1, "fixed": 2, "no_reservation": 3,
            "untrained": 4, "prior": 5}


@njit(cache=True, inline="always")
def state_features(time, horizon_unit, ready, nr, nf, m, completed, step, n, due, time_unit):
    urgent = 0
    for u in range(nr):
        urgent += due[ready[u]] < time + 2. * time_unit
    return np.array([1., step / n, squash(nr / m), (m - nf) / m,
                     urgent / nr, squash(time / horizon_unit), completed / n])


@njit(cache=True)
def episode(problem, theta, variant, audit):
    # Official-equivalent array states. Final schedules are replayed with public EventDrivenEnv.
    run, surplus, cost, due, idle, ptr, edges, net, degree, _, unit = problem
    n, m = run.shape
    horizon = 0.
    time = 0.
    completed = 0
    released = degree.copy()
    unplaced = degree.copy()
    scheduled = np.zeros(n, dtype=np.bool_)
    available = np.zeros(m)
    running = np.full(m, -1, dtype=np.int64)
    parent_finish = np.zeros(n)
    arrivals = np.zeros((n, m))
    ready = np.empty(n, dtype=np.int64)
    free = np.empty(m, dtype=np.int64)
    feature = np.empty((n * m, D))
    raw = np.empty((n * m, 11))
    logits = np.empty(n * m)
    burden = np.zeros(4)
    total = np.zeros(4)
    records = np.empty((n, 5))
    events = np.empty((n if audit else 0, 15))
    traced = [np.empty((0, 14), dtype=np.float64) for _ in range(0)]
    cover = 0
    max_cover = 0
    # run[:, 0] is work measured in VM-0 seconds.
    capacity = run[0, 0] / run[0]
    capacity /= capacity.sum()
    remaining = np.sum(run[:, 0]) * capacity[0]
    for s in range(n):
        while True:
            nf = 0
            for j in range(m):
                if available[j] <= time + EPS:
                    if running[j] >= 0:
                        t = running[j]
                        for e in range(ptr[t], ptr[t + 1]):
                            released[edges[e]] -= 1
                        completed += 1
                        running[j] = -1
                    free[nf] = j
                    nf += 1
            nr = 0
            for i in range(n):
                if released[i] == 0 and not scheduled[i]:
                    ready[nr] = i
                    nr += 1
            if nr and nf:
                break
            next_time = np.inf
            for j in range(m):
                if running[j] >= 0 and available[j] > time + EPS:
                    next_time = min(next_time, available[j])
            if not np.isfinite(next_time):
                raise RuntimeError("No remaining completion can advance the event clock")
            time = next_time
        size = nr * nf
        cover += size
        max_cover = max(max_cover, size)
        context = state_features(time, unit[1], ready, nr, nf, m, completed, s, n, due, unit[0])
        floor = time + remaining
        for j in range(m):
            floor += max(0., available[j] - time) * capacity[j]
        w, projected = score_frame(problem, time, horizon, ready, nr, free, nf, available, arrivals,
                                   parent_finish, unplaced, context, burden, theta, variant,
                                   feature, raw, logits, floor)
        chosen = np.argmax(logits[:size])
        t = ready[chosen // nf]
        v = free[chosen % nf]
        finish = projected[chosen // nf, v]
        start = max(time, available[v], arrivals[t, v])
        if audit:
            candidates = np.empty((size, 14), dtype=np.float64)
            for k in range(size):
                candidates[k, 0] = ready[k // nf]
                candidates[k, 1] = free[k % nf]
                candidates[k, 2] = logits[k]
                for j in range(11):
                    candidates[k, j + 3] = raw[k, j]
            traced.append(candidates)
            events[s, 0] = time
            events[s, 1] = nr
            events[s, 2] = nf
            events[s, 3] = size
            events[s, 4] = size
            events[s, 5] = chosen
            events[s, 6] = t
            events[s, 7] = v
            for k in range(4):
                events[s, 8 + k] = w[k]
            events[s, 12] = completed
            events[s, 13] = start
            events[s, 14] = finish
        records[s, 0] = time
        records[s, 1] = t
        records[s, 2] = v
        records[s, 3] = start
        records[s, 4] = finish
        makespan = max(0., finish - horizon)
        extra_energy = makespan * idle + surplus[t, v]
        cents = cost[t, v]
        tardy = max(0., finish - due[t])
        total[0] += makespan
        total[1] += extra_energy
        total[2] += cents
        total[3] += tardy
        increments = np.array([makespan / (unit[1] / n), extra_energy / (unit[2] / n),
                               cents / (unit[3] / n), tardy / unit[4]])
        for k in range(4):
            burden[k] = .96 * burden[k] + .04 * increments[k]
        remaining -= run[t, 0] * capacity[0]
        horizon = max(horizon, finish)
        available[v] = finish
        running[v] = t
        scheduled[t] = True
        for e in range(ptr[t], ptr[t + 1]):
            c = edges[e]
            unplaced[c] -= 1
            parent_finish[c] = max(parent_finish[c], finish)
            for j in range(m):
                arrivals[c, j] = max(arrivals[c, j], finish + net[e, v, j])
    return records, total, cover, max_cover, events, traced
