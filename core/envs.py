"""A policy only receives what the environment puts in the observation."""

from collections.abc import Callable

import gymnasium as gym
import numpy as np

Policy = Callable[[np.ndarray], int]


def rollout(env: gym.Env, policy: Policy, case: int, *, record: bool = False) -> float:
    """Complete one episode. A truncated simulation must not score as a success."""
    state, _ = env.reset(seed=case, options={"record": record})
    total = 0.0
    while True:
        action = policy(state)
        state, reward, done, truncated, _ = env.step(action)
        if truncated:
            raise RuntimeError(f"Truncated simulation in case {case}")
        total += reward
        if done:
            return total
