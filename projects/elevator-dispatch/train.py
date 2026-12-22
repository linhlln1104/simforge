"""Reproduce three Double DQNs without opening evaluation cases."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from core.envs import rollout
from core.policy import save_bundle
from core.train import DoubleDQN
from simforge.elevator_dispatch.env import SEEDS
from simforge.elevator_dispatch.observations import FEATURES, SCALE, Dispatch

ROOT = Path(__file__).resolve().parents[2]
TRAIN = range(12000, 24000)
VALID = range(24000, 24064)
EPISODES = 1600


def train(seed):
    start = perf_counter()
    rng = np.random.default_rng(seed)
    agent = DoubleDQN(len(FEATURES), seed)
    env = Dispatch()
    scores = []
    best = None
    for i in range(EPISODES):
        case = TRAIN.start + 4 * int(rng.integers(len(TRAIN) // 4)) + i % 4
        state, _ = env.reset(seed=case)
        epsilon = max(0.025, 0.22 - i / 5500)
        while not env.done:
            action = agent.choose(state, epsilon)
            before = env.potential
            following, reward, done, _, _ = env.step(action)
            # Reassign delayed waiting costs toward the dispatch that incurred them.
            # Before discounting, this difference telescopes to the actual queue integral.
            shaped = (reward + before - env.potential) / SCALE
            agent.observe(state, action, shaped, following, done)
            state = following
        if (i + 1) % 200 == 0:
            model = agent.online.export()
            avg = mean(-rollout(env, model, k) / env.total for k in VALID)
            if not scores or avg < min(scores):
                best = model
            scores.append(avg)
            print(f"seed {seed} | {i + 1:4d} | validation {avg:.4f} s", flush=True)
    elapsed = perf_counter() - start
    return best, dict(
        seed=seed,
        seconds=round(elapsed, 3),
        validation=scores,
        selected=200 * (1 + scores.index(min(scores))),
        decisions=agent.steps,
        updates=agent.updates,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs" / "elevator-dispatch" / "training"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models = {}
    records = []
    for seed in SEEDS:
        model, record = train(seed)
        models[seed] = model
        records.append(record)
        print(record, flush=True)
    save_bundle(args.output_dir / "policy.zip", models)
    (args.output_dir / "training.json").write_text(
        json.dumps(records, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
