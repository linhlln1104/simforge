"""Reproduce three cross-entropy policies without opening the benchmark maps."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from core.bundle import save_bundle
from core.report import write_json
from simforge.robot_coverage.env import SEEDS, floorplan, score
from simforge.robot_coverage.experiment import OUTPUT, learned


def train(seed):
    start = perf_counter()
    rng = np.random.default_rng(seed)
    val = [floorplan(i) for i in range(2000, 2064)]
    center = np.array(
        [
            -1.45,
            0.0,
            0.0,
            0.0,
            -0.11,
            0.18,
            0.0,
            0.48,
            -0.2,
            0.08,
            0.0,
            0.0,
            0.05,
            -1.0,
            -0.25,
            0.16,
            0.0,
        ]
    )
    scale = np.full_like(center, 0.65)
    history = []
    candidates = []
    for generation in range(20):
        maps = [floorplan(int(rng.integers(100, 249)) * 4 + j % 4) for j in range(12)]
        noise = rng.normal(size=(7, len(center)))
        pop = center + np.concatenate((noise, -noise)) * scale
        # Maximize episodic return, the fraction of reachable cells cleaned.
        rewards = np.array([100 - score(maps, learned(w)) for w in pop])
        elite = pop[np.argsort(-rewards)[:4]]
        center = 0.25 * center + 0.75 * elite.mean(axis=0)
        scale = np.maximum(0.15, 0.5 * scale + 0.5 * elite.std(axis=0))
        history.append(
            {
                "generation": generation + 1,
                "avg": float(rewards.mean()),
                "best": float(rewards.max()),
            }
        )
        if (generation + 1) % 4 == 0:
            candidates.append((score(val, learned(center)), generation + 1, center.tolist()))
    best = min(candidates)
    return {
        "weights": best[2],
        "generation": best[1],
        "validation": best[0],
        "history": history,
        "seconds": perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "training")
    out = parser.parse_args().output_dir
    models = {}
    records = {}
    for seed in SEEDS:
        model = train(seed)
        name = f"s{seed}"
        models[name] = model.pop("weights")
        records[name] = model
        print(
            f"Seed {seed} | selected {model['generation']} "
            f"| validation {model['validation']:.3f}% missed | {model['seconds']:.2f} s",
            flush=True,
        )
    out.mkdir(parents=True, exist_ok=True)
    save_bundle(out / "policy.zip", models)
    write_json(out / "training.json", records)


if __name__ == "__main__":
    main()
