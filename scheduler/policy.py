"""Compiled feature, forecast and learned actor calculations for all feasible pairs."""
import numpy as np
from numba import njit

PEERS = 6
FEATURES = (
    "finish_lag", "execution", "transfer_wait", "incremental_energy", "cost",
    "immediate_tardiness", "deadline_urgency", "critical_tail", "out_degree",
    "task_finish_opportunity", "task_energy_opportunity", "task_cost_opportunity",
    "makespan_extension", "vm_speed", "vm_input_affinity", "urgency_x_tardiness",
    "child_release_lag", "child_completion_lag", "child_tardiness",
    "pressure_weighted_peer_delay", "max_peer_tardiness_delta", "scarce_vm_x_urgency",
    "slack", "speed_mismatch", "capacity_overhang", "exposed_wait", "tail_price", "next_completion",
    "surplus_capacity_price",
)
FORECAST_FIELDS = ("frontier_children", "mean_child_release_lag_s",
                   "mean_child_proxy_finish_lag_s", "mean_child_proxy_tardiness_s",
                   "eligible_peers_in_panel", "weighted_peer_finish_delay_s",
                   "max_peer_tardiness_increase_s", "max_peer_delay_s",
                   "capacity_overhang_s", "exposed_wait_s", "next_completion_lag_s")
D = len(FEATURES)
# The primary actor uses the first 28 features. The extended cost-floor stage adds one
# coefficient column for surplus_capacity_price. Narrower actors ignore later features.
BASE_D = 28
# Domain prior for parameter-space RL. No separate guide runs during inference.
PRIOR = np.zeros((4, BASE_D))
PRIOR[:, [0, 2, 5, 6, 7, 9, 12, 16, 17, 18, 19, 20, 22, 23, 24, 25]] = (
    -.15, -2., -.1, .55, .18, -.24, -.08, -.03, -.025, -.16, -.10,
    -.30, -.38, -.65, -2.8, -.27)
PRIOR[0, [7, 24]] += [.35, -3.]
PRIOR[1, [3, 10]] = [-.15, -.12]
PRIOR[2, [4, 11]] = [-.28, -.35]
PRIOR[3, [6, 22, 25]] += [.65, -.55, -.75]
PRIOR[2, 26] = -2.8
PRIOR[0, 27] = -.22
SIGMA = .32 * np.abs(PRIOR) + .035


@njit(cache=True, inline="always")
def squash(value):
    return value / (1.0 + abs(value))


@njit(cache=True)
def preference(state, burden, fixed):
    if fixed:
        return np.full(4, .25)
    # All four components respond continuously to their state and observed load.
    cues = np.array([.48 * state[2] + .20 * state[3],
                     .38 * state[3] + .14 * state[5],
                     .38 * state[5] - .20 * state[2],
                     1.05 * state[4] + .25 * state[1]])
    for k in range(4):
        cues[k] += .42 * squash(burden[k])
    unnorm = np.exp(cues - np.max(cues))
    return .68 * unnorm / unnorm.sum() + .08


@njit(cache=True)
def score_frame(problem, time, horizon, ready, nr, free, nf, available, arrivals,
                parent_finish, unplaced_parents, state, burden, theta, variant,
                features, raw, logits, floor):
    run, surplus, cost, due, idle, ptr, edges, net, _, tail, unit = problem
    _, m = run.shape
    scale = unit[0]
    w = preference(state, burden, variant == 2)
    optim = np.empty((nr, m))
    best = np.empty(nr)
    second = np.empty(nr)
    best_vm = np.empty(nr, dtype=np.int64)
    ranks = np.empty((m, PEERS))
    panel = np.full((m, PEERS), -1, dtype=np.int64)
    ranks.fill(-1.)
    for u in range(nr):
        t = ready[u]
        best[u] = np.inf
        second[u] = np.inf
        best_vm[u] = -1
        for j in range(m):
            value = max(time, available[j], arrivals[t, j]) + run[t, j]
            optim[u, j] = value
            if value < best[u]:
                second[u] = best[u]
                best[u] = value
                best_vm[u] = j
            elif value < second[u]:
                second[u] = value
        # Fixed-size support for forecasting scarcity only. The actor scores every pair.
        if variant == 0 or variant == 2 or variant >= 4:
            j = best_vm[u]
            delta = second[u] - best[u]
            risk = 0.55 + .45 * squash((best[u] - due[t]) / scale)
            priority = min(delta / scale, 8.) * risk
            for h in range(PEERS):
                if priority > ranks[j, h]:
                    for k in range(PEERS - 1, h, -1):
                        ranks[j, k] = ranks[j, k - 1]
                        panel[j, k] = panel[j, k - 1]
                    ranks[j, h] = priority
                    panel[j, h] = u
                    break
    width = theta.shape[1]
    coef = np.zeros(D)
    for k in range(4):
        for d in range(width):
            coef[d] += w[k] * theta[k, d]
    pending = np.inf
    for j in range(m):
        if available[j] > time + 1e-9:
            pending = min(pending, available[j])
    row = 0
    for u in range(nr):
        t = ready[u]
        fastest = np.min(run[t])
        cheap = np.min(cost[t])
        efficient = np.min(surplus[t])
        urgency = squash((time + fastest - due[t]) / (3. * scale))
        for q in range(nf):
            v = free[q]
            finish = optim[u, v]
            r = run[t, v]
            lag = finish - time
            tardy = max(0., finish - due[t])
            extension = max(0., finish - horizon)
            f = features[row]
            f[0] = squash(lag / scale)
            f[1] = squash(r / scale)
            f[2] = squash((lag - r) / scale)
            f[3] = squash((r * idle / m + surplus[t, v]) / (unit[2] / run.shape[0]))
            f[4] = squash(cost[t, v] / (unit[3] / run.shape[0]))
            f[5] = squash(tardy / scale)
            f[6] = urgency
            f[7] = squash(tail[t] / (4. * scale))
            f[8] = squash((ptr[t + 1] - ptr[t]) / 2.)
            f[9] = squash((finish - best[u]) / scale)
            f[10] = squash((surplus[t, v] - efficient) / (unit[2] / run.shape[0]))
            f[11] = squash((cost[t, v] - cheap) / (unit[3] / run.shape[0]))
            f[12] = squash(extension / scale)
            f[13] = fastest / r
            f[14] = 1. / (1. + (lag - r) / scale)
            f[15] = f[5] * (1. + urgency) / 2.
            frontier = 0
            release_lag = 0.
            child_finish_lag = 0.
            child_late = 0.
            if variant != 1:
                for edge in range(ptr[t], ptr[t + 1]):
                    c = edges[edge]
                    if unplaced_parents[c] == 1:
                        frontier += 1
                        release = max(parent_finish[c], finish)
                        proxy = np.inf
                        for j in range(m):
                            vm_time = finish if j == v else available[j]
                            end = max(release, vm_time, arrivals[c, j], finish + net[edge, v, j]) + run[c, j]
                            proxy = min(proxy, end)
                        release_lag += release - time
                        child_finish_lag += proxy - time
                        child_late += max(0., proxy - due[c])
                if frontier:
                    release_lag /= frontier
                    child_finish_lag /= frontier
                    child_late /= frontier
            weight_sum = 0.
            weighted_delay = 0.
            peer_tardy = 0.
            max_delay = 0.
            peers = 0
            if variant == 0 or variant == 2 or variant >= 4:
                for h in range(PEERS):
                    other = panel[v, h]
                    if other < 0 or other == u:
                        continue
                    i = ready[other]
                    before = best[other]
                    after = min(second[other], max(finish, arrivals[i, v]) + run[i, v])
                    delta = max(0., after - before)
                    pressure = .55 + .45 * squash((before - due[i]) / scale)
                    weighted_delay += delta * pressure
                    weight_sum += pressure
                    peer_tardy = max(peer_tardy, max(0., after - due[i]) - max(0., before - due[i]))
                    max_delay = max(max_delay, delta)
                    peers += 1
                if peers:
                    weighted_delay /= weight_sum
            f[16] = squash(release_lag / scale)
            f[17] = squash(child_finish_lag / scale)
            f[18] = squash(child_late / scale)
            f[19] = squash(weighted_delay / scale)
            f[20] = squash(peer_tardy / scale)
            f[21] = squash(max_delay / scale) * (1. - urgency) / 2.
            # A cheap slow VM can protect a fast one only while both the
            # task deadline and the remaining aggregate work absorb the delay.
            slack = due[t] - time - fastest
            f[22] = np.arcsinh(slack / (4. * scale))
            f[23] = squash((r - fastest) / scale)
            overhang = 0.
            exposed = 0.
            if variant != 1:
                overhang = max(0., finish - max(floor, horizon))
                if variant != 3:
                    buffer = max(0., min(due[t], floor) - best[u])
                    exposed = max(0., finish - best[u] - buffer) + peer_tardy
            f[24] = np.log1p(overhang / scale)
            f[25] = np.log1p(exposed / scale)
            # Near the drain phase, any excess price per MI matters more:
            # machines may soon run out of ready work.
            f[26] = f[11] / (1. + max(0., floor - time) / (8. * scale)) if variant != 1 else 0.
            next_lag = min(pending, finish) - time if variant != 1 else 0.
            f[27] = squash(next_lag / scale)
            # When free VMs outnumber ready tasks, some VM will stay idle. Idle time is not
            # billed, so the price premium decides which VM idles, gated by spare slack.
            spare = max(0., slack - (r - fastest))
            f[28] = f[11] * max(0., (nf - nr) / nf) * squash(spare / (4. * scale))
            raw[row, 10] = next_lag
            raw[row, 8] = overhang
            raw[row, 9] = exposed
            raw[row, 0] = frontier
            raw[row, 1] = release_lag
            raw[row, 2] = child_finish_lag
            raw[row, 3] = child_late
            raw[row, 4] = peers
            raw[row, 5] = weighted_delay
            raw[row, 6] = peer_tardy
            raw[row, 7] = max_delay
            actor_score = 0.
            for d in range(width):
                actor_score += coef[d] * f[d]
            logits[row] = actor_score
            row += 1
    return w, optim


