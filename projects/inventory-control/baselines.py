"""Reproduce the grid search of both baseline controllers on development paths."""

from itertools import product

import numpy as np

from simforge.inventory_control.env import DEV, METHODS, batch, fitness

LABELS = {"b1": "Calendar target", "b2": "Age-aware target"}
PARAMS = {
    "b1": [1.75, 2.0, 0.75, 0, 0, 0, 0, -0.85, -0.25, 0, 0, 0],
    "b2": [2.375, 0, 0.5, 0.25, 0, 0, 0.5, -1.2, -0.25, 0, 0, 0],
}


def tune(dev):
    # b1: calendar order-up-to with optional demand level correction.
    # b2: age-aware order-up-to with expected expiry, fitted smoothing and terminal buffers.
    result = {}
    for name in METHODS[:2]:
        if name == "b1":
            grid = [
                [k, b, a, 0, 0, 0, 0, -0.85, -0.25, 0, 0, 0]
                for k, b, a in product(
                    np.arange(0.75, 2.76, 0.125), (-2, 0, 2), [0, 0.25, 0.5, 0.75, 1]
                )
            ]
        else:
            grid = [
                [k, 0, a, slow, 0, 0, x, z, -0.25, 0, 0, 0]
                for k, a, slow, x, z in product(
                    np.arange(0.75, 2.76, 0.125),
                    (0.25, 0.5, 0.75, 1),
                    (-0.25, 0, 0.25),
                    (0.5, 1.0),
                    (-0.6, -1.2),
                )
            ]
        weights = np.array(grid)
        values = np.concatenate([fitness(dev, g) for g in np.array_split(weights, 9)])
        result[name] = weights[values.argmin()].tolist()
        print(name, len(weights), values.min(), result[name], flush=True)
    return result


if __name__ == "__main__":
    if tune(batch(DEV)) != PARAMS:
        raise SystemExit("Development optima differ from frozen references.")
