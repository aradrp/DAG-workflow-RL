"""Offline fork diagnostics. Their outcomes never enter training or inference."""
import numpy as np

from benchmark import EventDrivenEnv
from .policy import PEERS

FOLLOW_UP = 12
SAMPLE_PROGRESS = (.15, .45, .75)


def eft(env, state, limit=FOLLOW_UP):
    steps = 0
    while steps < limit and not state["done"]:
        best = min(state["candidates"], key=lambda p: (p["eft_s"], p["task_id"], p["vm_id"]))
        state = env.step(best["task_id"], best["vm_id"])
        steps += 1
    return steps


def peer_panel(env, state, v, exclude, scale):
    candidates = []
    w = env.w
    for order, i in enumerate(state["ready_tasks"]):
        finishes = []
        for j in w.vm_ids:
            arrival = max((env.finish[p] + w.transfer_s(p, i, env.placement[p], j)
                           for p in w.parents[i]), default=0.)
            duration = w.tasks[w.tindex[i]].mi / w.vms[w.vindex[j]].mips
            finishes.append(max(env.time, env.available[j], arrival) + duration)
        rank = sorted(range(len(finishes)), key=lambda j: (finishes[j], j))
        if w.vm_ids[rank[0]] != v:
            continue
        value = finishes[rank[0]]
        risk = (value - w.deadlines[i]) / scale
        pressure = .55 + .45 * risk / (1. + abs(risk))
        second = finishes[rank[1]] if len(rank) > 1 else np.inf
        candidates.append((-min((second - value) / scale, 8.) * pressure, order, i, pressure))
    return [(i, pressure) for _, _, i, pressure in sorted(candidates)[:PEERS] if i != exclude]


def diagnose(workflow, events, blocks, scale):
    """Evaluate selected and alternative actions against an EFT continuation on forks."""
    env = EventDrivenEnv(workflow)
    state = env.observe()
    rows = []
    calls = steps = 0
    samples = set(int(p * len(events)) for p in SAMPLE_PROGRESS)
    for k in range(max(samples) + 1):
        row = events[k]
        chosen = int(row[5])
        if k in samples:
            block = blocks[k]
            # Use the same pre-action snapshot for both counterfactual branches.
            alternative = next((int(j) for j in np.argsort(-block[:, 2], kind="stable")
                                if j != chosen and block[j, 1] != block[chosen, 1]), None)
            if alternative is None and len(block) > 1:
                alternative = next(int(j) for j in np.argsort(-block[:, 2], kind="stable") if j != chosen)
            untreated = env.fork()
            calls += 1
            steps += eft(untreated, untreated.observe())
            for label, j in (("selected", chosen), ("alternative", alternative)):
                if j is None:
                    continue
                t = workflow.task_ids[int(block[j, 0])]
                v = workflow.vm_ids[int(block[j, 1])]
                raw = block[j, 3:]
                frontier = [c for c in workflow.children[t]
                            if all(p == t or p in env.scheduled for p in workflow.parents[c])]
                peers = peer_panel(env, state, v, t, scale)
                treated = env.fork()
                calls += 1
                pending = [f for f in env.available.values() if f > env.time + 1e-9]
                treated_state = treated.step(t, v)
                steps += 1 + eft(treated, treated_state)
                releases = [max(treated.finish[p] for p in workflow.parents[c]) - env.time for c in frontier]
                child_ends = [treated.finish[c] - env.time for c in frontier if c in treated.finish]
                observed_peers = [(treated.finish[p] - untreated.finish[p], weight)
                                  for p, weight in peers if p in treated.finish and p in untreated.finish]
                peer_effect = (sum(d * w for d, w in observed_peers) / sum(w for _, w in observed_peers)
                               if observed_peers and len(observed_peers) == len(peers) else None)
                release_target = float(np.mean(releases)) if releases else None
                child_target = float(np.mean(child_ends)) if frontier and len(child_ends) == len(frontier) else None
                if len(frontier) != int(raw[0]) or len(peers) != int(raw[4]):
                    raise AssertionError(f"Frontier/peer membership count mismatch at row {k + 1}")
                rows.append({"decision": k + 1, "probe_count": 1,
                             "next_prediction_s": float(raw[10]),
                             "next_target_s": min(pending + [treated.finish[t]]) - env.time, "alternative_type": label, "event_s": env.time,
                             "task_id": t, "vm_id": v, "frontier_count": len(frontier),
                             "release_prediction_s": float(raw[1]), "release_target_s": release_target,
                             "child_finish_prediction_s": float(raw[2]), "child_finish_target_s": child_target,
                             "frontier_children_with_observed_finish": len(child_ends),
                             "peer_count": len(peers), "peer_count_observed_both": len(observed_peers),
                             "peer_delay_prediction_s": float(raw[5]), "peer_delay_observed_s": peer_effect,
                             "followup_step_limit": FOLLOW_UP})
        t = workflow.task_ids[int(row[6])]
        v = workflow.vm_ids[int(row[7])]
        state = env.step(t, v)
    return rows, calls, steps

