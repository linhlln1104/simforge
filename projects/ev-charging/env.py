"""Four-bay charging simulator. A tick is 5 min. A power block is 3 kW = 0.25 kWh/tick."""

import numpy as np

from simforge.ev_charging.baselines import LABELS, priority

SEEDS = (11, 22, 33)
TEST = range(90000, 90048)
GROUPS = ("steady", "rush", "derating", "mixed-priority")
METHODS = ("b1", "b2", "s11", "s22", "s33")
STEPS = 72
BLOCK = 0.25
BAYS = 4
LEVELS = 4
P = np.arange(LEVELS)
PORTS = np.arange(BAYS)


def scenario(seed, group=None):
    """Arrival requests include a declared departure and a vehicle-specific rate limit."""
    rng = np.random.default_rng(seed)
    kind = seed % 4 if group is None else GROUPS.index(group)
    arrivals = np.zeros((STEPS, BAYS), dtype=int)
    rate = np.zeros_like(arrivals)
    left = np.zeros_like(arrivals)
    prices = np.asarray([0.13, 0.18, 0.31, 0.31, 0.22, 0.15]).repeat(12)
    feeder = np.full(STEPS, (8, 7, 9, 7)[kind], dtype=int)
    if kind == 2:
        begin = int(rng.integers(13, 29))
        feeder[begin : begin + 22] = rng.integers(3, 6)
    elif kind == 3:
        feeder[::4] = 5
    for i in range(BAYS):
        t = int(rng.integers(0, 4)) if kind != 1 else 0
        while t < STEPS - 3:
            stay = min(int(rng.integers(5, 18)), STEPS - t)
            cap = int(rng.integers(2, 5))
            if kind == 3:
                cap = (2, 3, 4, 4)[i]
                stay = min(stay if i <= 1 else int(rng.integers(4, 8)), STEPS - t)
            load = rng.uniform(*((0.38, 0.91), (0.70, 1.0), (0.56, 0.96), (0.47, 0.99))[kind])
            arrivals[t, i] = int(np.ceil(cap * stay * load))
            left[t : t + stay, i] = np.arange(stay, 0, -1)
            rate[t : t + stay, i] = cap
            t += stay + int(rng.integers(0, 3 if kind == 0 else 2))
    assert (arrivals <= rate * left).all()
    return arrivals, left, rate, feeder, prices


def batch(ids, group=None):
    return tuple(np.stack(s, axis=1) for s in zip(*(scenario(k, group) for k in ids), strict=True))


def allocate(need, left, rate, budget, mode, w):
    # Each feasible power block has its own marginal priority. Re-score LLF after
    # hypothetical allocations in the current tick. This splits power when slacks tie.
    n = need[..., None]
    d = left[None, :, :, None]
    r = rate[None, :, :, None]
    valid = P < np.minimum(n, r)
    work = (n - P) / np.maximum(1, r)
    slack = d - work
    if mode in LABELS:
        merit = priority(mode, d, slack)
    else:
        # Per-block score from observable quantities only. Marginal score declines
        # with block index, so each selected set is prefix-closed apart from ties.
        f = w.T[:, :, None, None, None]
        merit = (
            f[0] / np.maximum(1, d)
            + f[1] * d / 10
            + f[2] * r / 4
            + f[3] * (d == 1)
            + f[4] * (d <= 3)
            + f[5] * (n / np.maximum(1, r * d))
            - np.abs(f[6]) * slack
            - np.abs(f[7]) * P / 4
            + np.abs(f[8]) * (slack <= 1)
            + f[9] * np.maximum(0, n - r * d) / 4
            + f[10] * work / 10
        )
    merit = np.where(valid, merit, -1e8)
    flat = merit.reshape(*need.shape[:2], -1)
    rank = flat.argsort(axis=-1, kind="stable")[..., ::-1].argsort(axis=-1)
    return ((rank < budget[None, :, None]).reshape(valid.shape) & valid).sum(axis=-1)


def evaluate(data, mode, weights=None, trace=False):
    arrivals, ttl, capacity, limits, prices = data
    w = np.atleast_2d(weights)
    shape = (len(w), arrivals.shape[1])
    need = np.zeros((*shape, BAYS), int)
    shortage, missed, largest, given, cost = [np.zeros(shape) for _ in range(5)]
    records = []
    for t, (add, left, r, budget, price) in enumerate(
        zip(arrivals, ttl, capacity, limits, prices, strict=True)
    ):
        assert not np.any((need > 0) & (add > 0))
        need += add
        use = allocate(need, left, r, budget, mode, w)
        assert np.all((use >= 0) & (use <= need) & (use <= r)) and np.all(
            use.sum(axis=-1) <= budget
        )
        need -= use
        given += use.sum(axis=-1)
        cost += use.sum(axis=-1) * price * BLOCK
        due = (left == 1) * need
        shortage += due.sum(axis=-1)
        missed += (due > 0).sum(axis=-1)
        largest = np.maximum(largest, due.max(axis=-1))
        if trace:
            records.append(
                {
                    "tick": t,
                    "arrivals": add[0].tolist(),
                    "slots": left[0].tolist(),
                    "max": r[0].tolist(),
                    "allocation": use[0, 0].tolist(),
                    "limit": int(budget[0]),
                    "remaining": need[0, 0].tolist(),
                    "short_kwh": shortage[0, 0] * BLOCK,
                    "bill": cost[0, 0],
                }
            )
        need *= left > 1
    total = arrivals.sum(axis=(0, 2))
    count = (arrivals > 0).sum(axis=(0, 2))
    assert not need.any() and np.all(total == given + shortage)
    return shortage * BLOCK, 1 - missed / count, largest * BLOCK, cost, records
