"""Two dispatch rules calibrated on development schedules only."""

from itertools import product

import numpy as np

from simforge.elevator_dispatch.env import COUNTS, Lift

LABELS = {"b1": "Pickup ETA", "b2": "Marginal delay"}
SEARCH = range(100, 112)
VALIDATION = range(120, 148)


def _weights(wait=0.0, ride=0.0, load=0.0):
    # bid() starts with pickup ETA, added waiting, added ride, route length and load.
    return [1.0, wait, ride, 0.0, load] + [0.0] * (COUNTS - 5)


# Each rule also estimates the fraction of the remaining shaft that a new rider travels.
# Freeze the original optima so inference and evaluation never trigger a parameter search.
PARAMS = {
    "b1": (_weights(load=1.5), 1.0),
    "b2": (_weights(wait=1.5, ride=0.1), 0.75),
}


def action(observation, weights) -> int:
    """Observations are A minus B. Pick the cheaper car, preferring A on ties."""
    return int(observation @ np.asarray(weights, dtype=np.float32) > 0)


def _loss(cases, weights, pred):
    lift = Lift(pred)
    w = np.asarray(weights, dtype=np.float32)
    total = 0.0
    for case in cases:
        obs, _ = lift.reset(seed=case)
        while not lift.done:
            obs, *_ = lift.step(action(obs, w))
        total += sum(lift.waits) / lift.total
    return total / len(cases)


def tune():
    """Search 20 ETA and 48 delay variants, then validate the best six per rule."""
    grids = {
        "b1": [_weights(load=x) for x in (0.0, 0.75, 1.5, 3.0, 5.0)],
        "b2": [
            _weights(wait=x, ride=y) for x, y in product((0.25, 0.5, 1.0, 1.5), (0.1, 0.35, 0.8))
        ],
    }
    result = {}
    for name, grid in grids.items():
        candidates = sorted(
            (_loss(SEARCH, w, pred), w, pred) for w, pred in product(grid, (0.25, 0.5, 0.75, 1.0))
        )
        _, best, fraction = min(
            (_loss(VALIDATION, w, pred), w, pred) for _, w, pred in candidates[:6]
        )
        result[name] = (best, fraction)
    return result


if __name__ == "__main__":
    fitted = tune()
    print(fitted)
    if fitted != PARAMS:
        raise SystemExit("Calibration differs from the frozen baseline parameters.")
