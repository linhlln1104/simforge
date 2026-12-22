"""Policies rank routes to the nearest reachable unclean cell."""

from math import isfinite
from pathlib import Path

from core.bundle import load_bundle
from simforge.robot_coverage.baselines import PARAMS, nearest, zigzag
from simforge.robot_coverage.env import SEEDS, Result

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parents[1]
POLICY = ROOT / "assets" / PROJECT.name / "policy.zip"
OUTPUT = ROOT / "outputs" / PROJECT.name


def learned(values):
    weights = tuple(float(v) for v in values)
    if len(weights) != 17 or not all(isfinite(v) for v in weights):
        raise ValueError("Expected 17 finite route weights")

    def key(x):
        return sum(a * b for a, b in zip(weights, x, strict=True))

    return key


def policies(path: Path = POLICY):
    model = load_bundle(path)
    return {
        "b1": zigzag(*PARAMS["b1"]),
        "b2": nearest(*PARAMS["b2"]),
        **{f"s{s}": learned(model[f"s{s}"]) for s in SEEDS},
    }


def metrics(name: str, result: Result):
    return {
        "method": name,
        "missed": result.missed,
        "clean": result.covered,
        "reachable": result.size,
        "energy": result.energy,
        "revisits": result.moves + 1 - result.covered,
        "docked": result.docked,
    }
