"""Run any of the five controllers on the same simulator."""

import math
from functools import partial
from pathlib import Path

from core.envs import rollout
from core.policy import load_policy
from simforge.elevator_dispatch import baselines
from simforge.elevator_dispatch.env import SEEDS, Lift
from simforge.elevator_dispatch.observations import FEATURES, Dispatch

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets" / "elevator-dispatch"
OUTPUT = ROOT / "outputs" / "elevator-dispatch"
POLICY = ASSETS / "policy.zip"
HOLD = range(91000, 91048)


def network(path, seed):
    if seed not in SEEDS:
        raise ValueError(f"Unknown policy seed {seed}")
    return load_policy(path, seed, len(FEATURES))


def episode(case, method, *, group=None, intensity=1.0, model=None, record=False):
    if method in baselines.PARAMS:
        weights, pred = baselines.PARAMS[method]
        env = Lift(pred, group, intensity)
        policy = partial(baselines.action, weights=weights)
    else:
        if model is None:
            raise ValueError("Provide a saved model for a learned controller")
        env = Dispatch(group, intensity)
        policy = model
    total = -rollout(env, policy, case, record=record)
    if total != sum(env.waits) or len(env.journey) != env.total or env.awaiting:
        raise RuntimeError(f"Unreconciled passenger counts in case {case}")
    return {
        "method": method,
        "n": env.total,
        "wait": total / env.total,
        "p95": sorted(env.waits)[math.ceil(0.95 * env.total) - 1],
        "peak": max(env.waits),
        "journey": sum(env.journey) / env.total,
    }, env.frames
