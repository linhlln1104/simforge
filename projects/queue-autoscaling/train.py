"""Calibrate reference controllers and train all three CEM policies from scratch."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from core.bundle import save_bundle
from core.report import write_json
from simforge.queue_autoscaling.baselines import tune
from simforge.queue_autoscaling.env import SEEDS, demand, score
from simforge.queue_autoscaling.experiment import OUTPUT, Agent

TRAIN = range(3000, 3320)
VALID = range(2000, 2032)


def fit():
    fitted = tune()
    valid = [demand(seed) for seed in VALID]
    records = []
    for seed in SEEDS:
        start = perf_counter()
        rng = np.random.default_rng(seed)
        center = np.array([0.5, 0.45, 0.45, 0.2, 0.0, 0.2, 0.0, 0.0])
        std = np.array([1.0, 0.25, 0.28, 0.15, 0.2, 0.5, 0.25, 0.15])
        history = []
        for _ in range(18):
            cases = [
                demand(TRAIN.start + 4 * int(rng.integers(len(TRAIN) // 4)) + j % 4)
                for j in range(12)
            ]
            noise = rng.standard_normal((9, 8))
            population = center + np.concatenate([noise, -noise]) * std
            returns = np.asarray([score(Agent, p, cases)[0] for p in population])
            elite = population[np.argsort(-returns)[:5]]
            center = 0.25 * center + 0.75 * elite.mean(axis=0)
            std = np.maximum(
                0.1 * np.array([1, 0.25, 0.28, 0.15, 0.2, 0.5, 0.25, 0.15]),
                0.5 * std + 0.5 * elite.std(axis=0),
            )
            history.append(center.tolist())
        models = [(params, score(Agent, params, valid)) for params in history]
        chosen = min(models, key=lambda row: (row[1][1], row[1][2], -row[1][0]))
        fitted[f"s{seed}"] = chosen[0]
        record = dict(
            seed=seed,
            seconds=round(perf_counter() - start, 4),
            generation=models.index(chosen) + 1,
            validation_return=chosen[1][0],
            validation_violations=chosen[1][1],
            validation_cost=chosen[1][2],
        )
        records.append(record)
        print(record, flush=True)
    return fitted, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "training")
    out = parser.parse_args().output_dir
    fitted, records = fit()
    save_bundle(out / "policy.zip", fitted)
    write_json(out / "training.json", records)


if __name__ == "__main__":
    main()
