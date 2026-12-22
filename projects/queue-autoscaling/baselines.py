"""Conventional scaling rules with a shared grid search on calibration traffic."""

import math
from collections import deque

from simforge.queue_autoscaling.env import TICKS, demand, score

LABELS = {"b1": "Utilization target", "b2": "Backlog per worker"}
CALIBRATION = range(1200, 1248)


class Utilization:
    def __init__(self, target, stabilize):
        self.target = target
        self.memory = deque(maxlen=stabilize + 1)

    def __call__(self, active, booting, work, queued, rate, avg, trend, oldest):
        # Stabilize downscaling by taking peak recommendation over recent decisions.
        self.memory.append(math.ceil((work / TICKS) / self.target))
        return max(self.memory)


class Backlog:
    def __init__(self, per_worker, reserve, stabilize):
        self.per_worker = per_worker
        self.reserve = reserve
        self.memory = deque(maxlen=stabilize + 1)

    def __call__(self, active, booting, work, queued, rate, avg, trend, oldest):
        self.memory.append(math.ceil(queued / self.per_worker + self.reserve * avg))
        return max(self.memory)


def tune():
    calibration = [demand(seed) for seed in CALIBRATION]

    def select(factory, options):
        scored = [(p, score(factory, p, calibration)) for p in options]
        best = min(scored, key=lambda row: (row[1][1], row[1][2], -row[1][0]))
        print(factory.__name__, len(scored), best, flush=True)
        return best[0]

    b1 = select(
        Utilization,
        [
            (goal, steps)
            for goal in (
                0.40,
                0.45,
                0.50,
                0.55,
                0.6,
                0.65,
                0.7,
                0.75,
                0.8,
                0.85,
                0.9,
                0.95,
            )
            for steps in (0, 1, 2, 3, 5, 8)
        ],
    )
    b2 = select(
        Backlog,
        [
            (per, reserve, steps)
            for per in (3, 5, 8, 12, 16, 20, 25, 30)
            for reserve in (0, 0.5, 0.7, 0.8, 0.9, 1, 1.1)
            for steps in (0, 1, 3)
        ],
    )
    return {"b1": list(b1), "b2": list(b2)}


if __name__ == "__main__":
    print(tune())
