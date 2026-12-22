"""Controllers and fixed experiment settings for the queue simulation."""

import math
from pathlib import Path

from simforge.queue_autoscaling.baselines import Backlog, Utilization
from simforge.queue_autoscaling.env import PERIOD, SEEDS, TICKS, simulate

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets" / "queue-autoscaling"
POLICY = ASSETS / "policy.zip"
OUTPUT = ROOT / "outputs" / "queue-autoscaling"
HOLD = range(90000, 90048)
METHODS = ("b1", "b2", *(f"s{k}" for k in SEEDS))


class Agent:
    def __init__(self, *params):
        self.w = params

    def __call__(self, active, booting, work, queued, rate, avg, trend, oldest):
        bias, r, a, q, g, age, p, h = self.w
        return math.ceil(
            bias
            + r * rate
            + a * avg
            + q * queued / TICKS
            + g * trend
            + age * oldest / PERIOD
            + p * booting
            + h * active
        )


def episode(scenario, method, params, *, record=False):
    if method not in METHODS:
        raise ValueError(f"Unknown controller {method}")
    factory = {"b1": Utilization, "b2": Backlog}.get(method, Agent)
    controller = factory(*params[method])
    result, frames = simulate(scenario, controller, full=True, trace=record)
    return {"method": method, **result}, frames
