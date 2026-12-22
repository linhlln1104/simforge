"""Offline maximum flow for the fixed test set. No training or policy selection."""

from collections import deque

import numpy as np

from simforge.ev_charging import env as p


def optimum(case):
    starts, left, caps, budget, _ = p.scenario(case)
    end = p.STEPS + 1
    # 0 = source, 1..STEPS = charging slots, end = sink, remaining nodes = sessions.
    sessions = np.argwhere(starts > 0)
    graph = [{} for _ in range(end + 1 + len(sessions))]

    def add(u, v, k):
        graph[u][v] = int(k)
        graph[v][u] = 0

    for t, lim in enumerate(budget):
        add(0, t + 1, lim)
    for j, (t, i) in enumerate(sessions, start=end + 1):
        add(j, end, starts[t, i])
        for a in range(t, t + left[t, i]):
            add(a + 1, j, caps[a, i])
    original = [row.copy() for row in graph]
    flow = 0
    while True:
        prev = {0: 0}
        todo = deque([0])
        while todo and end not in prev:
            a = todo.popleft()
            for b, c in graph[a].items():
                if c and b not in prev:
                    prev[b] = a
                    todo.append(b)
        if end not in prev:
            break
        b = end
        delta = 1 << 30
        while b:
            delta = min(delta, graph[prev[b]][b])
            b = prev[b]
        b = end
        while b:
            a = prev[b]
            graph[a][b] -= delta
            graph[b][a] += delta
            b = a
        flow += delta
    # The final reachable set certifies an equal-capacity cut.
    cut = sum(cap for a in prev for b, cap in original[a].items() if b not in prev)
    assert cut == flow and flow <= min(starts.sum(), budget.sum())
    return (starts.sum() - flow) * p.BLOCK


def audit(rows):
    certificates = []
    for row in rows:
        lower = float(optimum(row["case"]))
        if any(row[k] < lower for k in p.METHODS):
            raise RuntimeError("A policy exceeded the offline optimum")
        certificates.append(
            {
                "case": row["case"],
                "offline_minimum_kwh_short": lower,
                "best_baseline_kwh_short": min(row["b1"], row["b2"]),
            }
        )
    return certificates
