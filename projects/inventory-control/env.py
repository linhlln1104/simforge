"""Vectorized bakery simulation. One order before each selling day, oldest stock first."""

import numpy as np

from simforge.inventory_control.observations import DAYS, order_quantity

SEEDS = (11, 22, 33)
METHODS = ("b1", "b2", "s11", "s22", "s33")
GROUPS = ("steady", "weekend", "promotion", "level-shift")
# Costs per tray. All closing stock is discarded and no order stays outstanding.
BUY, HOLD, WASTE, MISS = 1.0, 0.12, 0.60, 6.0
DEV = range(20000, 20192)
TEST = range(90000, 90048)
FILL_MIN = 0.95
FLOOR = 0.90


def schedule(seed, group=None):
    rng = np.random.default_rng(seed)
    kind = seed % len(GROUPS) if group is None else GROUPS.index(group)
    scale = rng.uniform(9, 19)
    promo = np.zeros(DAYS)
    calendar = np.ones(DAYS) * scale
    if kind in (1, 2, 3):
        calendar *= np.array([0.83, 0.87, 0.90, 0.97, 1.04, 1.51, 1.43])[np.arange(DAYS) % 7]
    if kind == 2:
        promo[rng.choice(DAYS, 10, replace=False)] = rng.uniform(0.45, 1.1, 10)
        calendar *= 1 + promo
    # Demand, including recorded unserved orders, is revealed only after closing.
    shock = np.zeros(DAYS)
    for t in range(1, DAYS):
        shock[t] = 0.83 * shock[t - 1] + rng.normal(0, 0.078 if kind else 0.028)
    if kind == 3:
        shock[int(rng.integers(19, 39)) :] += rng.choice([-0.39, 0.31])
    actual = rng.poisson(calendar * np.exp(shock))
    return calendar, actual


def batch(ids, group=None):
    rows = [schedule(i, group) for i in ids]
    return tuple(np.stack(x).T for x in zip(*rows, strict=True))


def transition(old, recent, order, need, final):
    """``old`` stock is on its final day of sale. Sell the earliest expiry first."""
    lost = np.maximum(need - (old + recent + order), 0)
    expired = np.maximum(old - need, 0)
    carry = np.maximum(recent - np.maximum(need - old, 0), 0)
    fresh = np.maximum(order - np.maximum(need - old - recent, 0), 0)
    if final:
        expired = expired + carry + fresh
        carry = carry * 0
        fresh = fresh * 0
    cost = BUY * order + HOLD * (carry + fresh) + WASTE * expired + MISS * lost
    return carry, fresh, expired, lost, cost


def simulate(data, weights, trace=False):
    mu, actual = data
    # Rows are candidate policies, columns are independent demand paths.
    w = np.atleast_2d(weights).T[:, :, None]
    shape = (w.shape[1], mu.shape[1])
    if trace and shape != (1, 1):
        raise ValueError("Record exactly one policy on one scenario")

    old, recent, loss, disposed, cost, orders, kept = [np.zeros(shape) for _ in range(7)]
    fast, slow, last, previous = [np.zeros(mu.shape[1]) for _ in range(4)]
    records = []
    for t, (m, d) in enumerate(zip(mu, actual, strict=True)):
        order = order_quantity(w, t, m, old, recent, fast, slow, last, previous)
        carry, fresh, expired, short, daily_cost = transition(old, recent, order, d, t == DAYS - 1)
        if trace:
            assert np.all(old + recent + order == carry + fresh + expired + d - short)
            records.append(
                {
                    "day": t + 1,
                    "old": int(old[0, 0]),
                    "recent": int(recent[0, 0]),
                    "order": int(order[0, 0]),
                    "demand": int(d[0]),
                    "sold": int(d[0] - short[0, 0]),
                    "lost": int(short[0, 0]),
                    "wasted": int(expired[0, 0]),
                    "carry": int(carry[0, 0] + fresh[0, 0]),
                    "cost": float(daily_cost[0, 0]),
                    "total": float(cost[0, 0] + daily_cost[0, 0]),
                }
            )
        old, recent = carry, fresh
        cost += daily_cost
        disposed += expired
        loss += short
        orders += order
        kept += carry + fresh
        previous, last = last, (d / m - 1).clip(-0.9, 1.5)
        fast = 0.62 * fast + 0.38 * last
        slow = 0.89 * slow + 0.11 * last
    demand = actual.sum(axis=0)
    assert np.all(orders == demand - loss + disposed)
    assert np.allclose(cost, orders * BUY + kept * HOLD + disposed * WASTE + loss * MISS)
    unfilled = np.divide(loss, demand, out=np.zeros_like(loss), where=demand > 0)
    return cost / DAYS, 1 - unfilled, disposed, orders, records


def fitness(data, weights):
    cost, fill, _, _, _ = simulate(data, weights)
    return (
        cost.mean(axis=1)
        + 60 * np.maximum(FILL_MIN - fill.mean(axis=1), 0)
        + 12 * np.maximum(FLOOR - fill, 0).mean(axis=1)
    )
