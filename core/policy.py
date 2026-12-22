"""Inference for a two-action residual Q network. Only numeric arrays are loaded."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PairQ:
    """Score a pair in both orders, using column zero as a fixed prior."""

    layers: tuple[tuple[np.ndarray, np.ndarray], ...]

    def scores(self, state: np.ndarray) -> np.ndarray:
        x = np.concatenate((state, state[::-1]), axis=1)
        for w, b in self.layers[:-1]:
            x = np.maximum(x @ w.T + b, 0)
        w, b = self.layers[-1]
        return state[:, 0] + (x @ w.T + b)[:, 0]

    def __call__(self, state):
        return int(self.scores(state).argmax())


def save_bundle(path: Path, models: dict[int, PairQ]) -> None:
    arrays = {}
    for seed, model in models.items():
        for i, (w, b) in enumerate(model.layers):
            arrays[f"s{seed}_w{i}"] = w
            arrays[f"s{seed}_b{i}"] = b
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)


def load_policy(path: Path, seed: int, inputs: int) -> PairQ:
    layers = []
    with np.load(path, allow_pickle=False) as data:
        width = 2 * inputs
        for i in range(3):
            w, b = data[f"s{seed}_w{i}"], data[f"s{seed}_b{i}"]
            if w.dtype != np.float32 or b.dtype != np.float32:
                raise ValueError("Expected float32 weights")
            if b.ndim != 1 or w.shape != (b.size, width) or not b.size:
                raise ValueError("Incompatible policy dimensions")
            if not (np.isfinite(w).all() and np.isfinite(b).all()):
                raise ValueError("Nonfinite policy parameter")
            layers.append((w, b))
            width = b.size
        if width != 1:
            raise ValueError("Expected one residual per action")
    return PairQ(tuple(layers))
