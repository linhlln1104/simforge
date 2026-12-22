"""Frozen controllers and paired bakery replays."""

from pathlib import Path

import numpy as np

from core.bundle import load_bundle, save_bundle
from simforge.inventory_control.baselines import PARAMS
from simforge.inventory_control.env import METHODS, batch, simulate

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parents[1]
OUTPUT = ROOT / "outputs" / PROJECT.name
POLICY = ROOT / "assets" / PROJECT.name / "policy.zip"
UNIT = "cost units/day"


def encode(path, agents):
    save_bundle(path, {"project": PROJECT.name, "agents": agents})


def controllers(path=POLICY):
    data = load_bundle(path)
    agents = data.get("agents")
    if data.get("project") != PROJECT.name or not isinstance(agents, dict):
        raise ValueError("Expected bakery policies")
    if set(agents) != set(METHODS[2:]):
        raise ValueError("Expected all three bakery policy seeds")
    for values in agents.values():
        if not isinstance(values, list) or len(values) != 12:
            raise ValueError("Each controller needs twelve coefficients")
        if any(type(v) not in (int, float) or not np.isfinite(v) for v in values):
            raise ValueError("Expected finite numeric policy coefficients")
    return PARAMS | {k: agents[k] for k in METHODS[2:]}


def episode(data, method, weights):
    cost, fill, waste, orders, records = simulate(data, weights, trace=True)
    demand = int(data[1].sum())
    table = {
        "method": method,
        "cost": float(cost[0, 0]),
        "demand": demand,
        "ordered": int(orders[0, 0]),
        "lost": sum(r["lost"] for r in records),
        "waste": int(waste[0, 0]),
        "fill_pct": 100 * float(fill[0, 0]),
    }
    return table, records


def paired(case, group, seed, baseline, policy=POLICY):
    models = controllers(policy)
    data = batch([case], group)
    return [episode(data, m, models[m]) for m in (f"s{seed}", baseline)]
