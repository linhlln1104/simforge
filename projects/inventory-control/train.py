"""Cross-entropy method for 12 ordering coefficients. Does not read the scoring split."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from core.report import write_json
from simforge.inventory_control.baselines import PARAMS, tune
from simforge.inventory_control.env import DEV, SEEDS, batch, fitness
from simforge.inventory_control.experiment import OUTPUT, encode


def train(seed, dev):
    rng = np.random.default_rng(seed)
    center = np.array([1.6, 0, 0.6, 0.1, 0.0, 0.0, 0.75, -0.9, -0.25, 0.0, 0.0, 0.0])
    init = np.array([0.45, 1.4, 0.32, 0.27, 0.15, 0.11, 0.25, 0.35, 0.32, 0.45, 0.24, 0.15])
    sigma = init.copy()
    snapshots = []
    for epoch in range(36):
        start = 10000 + epoch * 100
        train_set = batch(start + rng.choice(100, 64, replace=False))
        noise = rng.normal(size=(20, len(center)))
        population = center + np.vstack((noise, -noise)) * sigma
        elite = population[fitness(train_set, population).argsort()[:8]]
        center = 0.3 * center + 0.7 * elite.mean(axis=0)
        sigma = np.maximum(0.08 * init, 0.55 * sigma + 0.45 * elite.std(axis=0))
        if epoch % 4 == 3:
            snapshots.append(center.copy())
    return snapshots[fitness(dev, snapshots).argmin()].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "training")
    out = parser.parse_args().output_dir
    dev = batch(DEV)
    if tune(dev) != PARAMS:
        raise RuntimeError("The original baseline calibration did not reproduce")
    active = {}
    metrics = []
    for seed in SEEDS:
        start = perf_counter()
        weights = train(seed, dev)
        elapsed = perf_counter() - start
        active[f"s{seed}"] = weights
        metrics.append(
            {"seed": seed, "seconds": elapsed, "validation": float(fitness(dev, weights)[0])}
        )
        print(f"Seed {seed} in {elapsed:.3f} s")
    encode(out / "policy.zip", active)
    write_json(out / "training.json", metrics)


if __name__ == "__main__":
    main()
