"""FIFO request queue with 3 s service ticks, 15 s decisions and a two-interval startup."""

import math
from dataclasses import dataclass
from functools import lru_cache
from statistics import mean

import numpy as np

TICKS = 5
PERIOD = 15
HORIZON = 80
MAX_WORKERS = 32
INITIAL = 8
SEEDS = (11, 22, 33)
GROUPS = ("steady", "peak", "flash", "double")
P95_LIMIT = 60
LATE_LIMIT = 90
LATE_SHARE = 0.01


@dataclass
class Demand:
    seed: int
    group: str
    arrivals: list[int]
    request_ticks: list[int]
    due60: list[int]
    due90: list[int]


@lru_cache(maxsize=500)
def demand(seed: int, group: str | None = None) -> Demand:
    """Generate a reproducible trace. Only the grader sees future arrivals."""
    rng = np.random.default_rng(seed)
    scale = rng.uniform(0.9, 1.12)
    base = rng.uniform(3.5, 6.5)
    x = np.arange(HORIZON * TICKS) / TICKS

    def pulse(center, sigma):
        return np.exp(-0.5 * ((x - center) / sigma) ** 2)

    k = seed % 4 if group is None else GROUPS.index(group)
    if k == 0:
        load = base + 1.1 * np.sin(x / 8 + rng.uniform(0, 6))
    elif k == 1:
        load = base + rng.uniform(10, 16) * pulse(rng.uniform(30, 53), rng.uniform(6, 12))
    elif k == 2:
        onset = rng.integers(17, 55)
        load = base + rng.uniform(10, 16) * ((x >= onset) & (x < onset + rng.integers(5, 14)))
    else:
        onset = rng.integers(16, 34)
        load = (
            base
            + rng.uniform(9, 13) * pulse(onset, 3)
            + rng.uniform(10, 14) * pulse(onset + rng.integers(10, 23), 4)
        )
    arrivals = rng.poisson(scale * load)
    ticks = np.repeat(np.arange(len(x)), arrivals).tolist()
    # At tick 20, requests from tick 0 exceed a 60 s service deadline.
    cumulative = np.cumsum(arrivals).tolist()
    return Demand(
        seed,
        GROUPS[k],
        arrivals.tolist(),
        ticks,
        [0] * (P95_LIMIT // 3) + cumulative,
        [0] * (LATE_LIMIT // 3) + cumulative,
    )


def bound(desired):
    return max(1, min(MAX_WORKERS, desired))


def simulate(d, controller, full=False, trace=False):
    """Serve identical input traces in FIFO order until work and paid boots are drained."""
    active = INITIAL
    soon = later = order = 0
    seen = done = cost = excess = late = 0
    avg = last = INITIAL
    service = []
    frames = []
    i = 0
    queued = 0
    tick = 0
    total = len(d.request_ticks)
    while i < HORIZON or done < total or soon or later or order:
        active += soon
        soon = later
        later = order
        order = 0
        boot = soon + later
        before = seen
        work = 0
        cost += (active + boot) * PERIOD
        for _ in range(TICKS):
            if tick < len(d.arrivals):
                seen += d.arrivals[tick]
            old_done = done
            done = min(done + active, seen)
            work += done - old_done
            # Requests completed in this tick that missed each deadline, by FIFO position.
            excess += max(0, min(done, d.due60[tick] if tick < len(d.due60) else total) - old_done)
            late += max(0, min(done, d.due90[tick] if tick < len(d.due90) else total) - old_done)
            if full:
                service.extend([tick + 1] * (done - old_done))
            tick += 1
        queued = seen - done
        rate = (seen - before) / TICKS
        avg = 0.50 * avg + 0.50 * rate
        oldest = (tick - d.request_ticks[done]) * 3 if queued else 0
        desired = bound(controller(active, boot, work, queued, rate, avg, rate - last, oldest))
        # Once all work is complete, drain committed boots without placing new orders.
        if i + 1 >= HORIZON and done == total:
            desired = 1
        if trace:
            frames.append(
                {
                    "t": tick * 3,
                    "active": active,
                    "boot": boot,
                    "desired": desired,
                    "queued": queued,
                    "done": done,
                    "seen": seen,
                    "arrivals": seen - before,
                    "oldest": oldest,
                    "cost": cost,
                    "late": late,
                    "excess": excess,
                }
            )
        # A new worker starts billing next interval and needs two entire paid
        # intervals before it can serve. Already committed boots cannot be cancelled.
        if desired < active + boot:
            active = max(1, desired - boot)
        else:
            order = desired - active - boot
        last = rate
        i += 1
        assert 1 <= active <= active + boot + order <= MAX_WORKERS
        assert i <= HORIZON + total + 5
    assert done == seen == total
    bad = 100 * excess > 5 * total or 100 * late > total
    if full:
        latency = (np.asarray(service) - np.asarray(d.request_ticks)) * 3
        assert len(latency) == total and latency.min() >= 3
        assert np.sum(latency > P95_LIMIT) == excess and np.sum(latency > LATE_LIMIT) == late
        p95 = int(np.sort(latency)[math.ceil(0.95 * total) - 1])
        assert bad == (p95 > P95_LIMIT or late / total > LATE_SHARE)
        out = {
            "cost": cost,
            "n": total,
            "p95": p95,
            "late": late,
            "late_pct": 100 * late / total,
            "violation": int(bad),
            "max_latency": int(latency.max()),
            "mean_latency": float(latency.mean()),
            "seconds": i * PERIOD,
        }
        return out, frames
    # Undiscounted return includes all running and booting costs, with terminal
    # penalty for deadline misses and risk near either service limit.
    reward = -(
        cost / 1000
        + 100 * bad
        + 500 * max(0, excess / total - 0.025)
        + 2000 * max(0, late / total - 0.003)
    )
    return reward, bad, cost


def score(factory, params, scenarios):
    results = [simulate(d, factory(*params)) for d in scenarios]
    return (
        mean(r[0] for r in results),
        sum(r[1] for r in results),
        mean(r[2] for r in results),
    )
