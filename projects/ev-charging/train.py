"""Train three policies on development schedules only."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from core.bundle import save_bundle
from core.report import write_json
from simforge.ev_charging.env import SEEDS, batch, evaluate
from simforge.ev_charging.experiment import OUTPUT


def objective(data, w):
    loss, complete, worst, _, _ = evaluate(data, "agent", w)
    return (loss + 0.1 * (1 - complete) + 0.01 * worst).mean(axis=1)


def train(seed, dev):
    rng = np.random.default_rng(seed)
    center = np.array([0.35, -0.2, 0.0, 0.2, 0.0, 0.2, 1.0, 0.6, 1.0, -0.3, 0.0])
    init = np.array([1.0, 0.8, 1.0, 1.0, 0.7, 0.6, 0.5, 0.4, 0.75, 0.75, 0.3])
    scale = init.copy()
    checkpoints = []
    for j in range(24):
        data = batch(10000 + 100 * j + rng.choice(100, 20, replace=False))
        noise = rng.normal(size=(14, len(center)))
        candidates = center + np.vstack([noise, -noise]) * scale
        candidates[:, -1] = np.abs(candidates[:, -1])
        elite = candidates[objective(data, candidates).argsort()[:6]]
        center = 0.35 * center + 0.65 * elite.mean(axis=0)
        scale = np.maximum(0.09 * init, 0.55 * scale + 0.45 * elite.std(axis=0))
        if j % 4 == 3:
            checkpoints.append(center.copy())
    pop = np.stack(checkpoints)
    return pop[objective(dev, pop).argmin()].tolist()


def fit(output_dir):
    times = {}
    models = {}
    dev = batch(range(20000, 20096))
    for seed in SEEDS:
        t = perf_counter()
        models["s" + str(seed)] = train(seed, dev)
        times[str(seed)] = perf_counter() - t
        print(seed, times[str(seed)], flush=True)
    save_bundle(output_dir / "policy.zip", models)
    write_json(output_dir / "training.json", times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "training")
    fit(parser.parse_args().output_dir)
