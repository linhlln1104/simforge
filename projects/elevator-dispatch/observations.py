"""Simultaneous bids with queue ages. Every component is visible at decision time."""

import gymnasium as gym
import numpy as np

from simforge.elevator_dispatch.env import Lift, forecast

FEATURES = (
    "prior",
    "eta",
    "delay",
    "ride",
    "extra",
    "load",
    "calls",
    "waiting",
    "distance",
    "direction",
    "idle",
    "behind",
    "moving",
    "position",
    "lobby",
    "floor",
    "down",
    "oldest",
    "mean_age",
    "call_age",
    "forecast_wait",
    "busy_time",
    "queue_size",
    "lobby_eta",
    "down_eta",
    "down_stops",
    "recent_lobby",
    "recent_down",
)
SCALE = 24.0


class Dispatch(Lift):
    """One feature row per candidate. The same model evaluates both orderings."""

    def __init__(self, group=None, intensity=1.0):
        super().__init__(group=group, intensity=intensity)
        self.observation_space = gym.spaces.Box(-1e6, 1e6, (2, len(FEATURES)), np.float32)

    def reset(self, **kwargs):
        self.recent_lobby = 0.0
        self.recent_down = 0.0
        return super().reset(**kwargs)

    def step(self, action):
        if self.done or not self.action_space.contains(action):
            raise ValueError("Expected a valid dispatch decision and car 0 or 1")
        (floor, direction), _ = self.todo[0]
        self.recent_lobby = 0.88 * self.recent_lobby + 0.12 * (floor == 0)
        self.recent_down = 0.88 * self.recent_down + 0.12 * (direction < 0)
        return super().step(action)

    def obs(self):
        self.potential = 0.0
        if self.done:
            return np.zeros(self.observation_space.shape, np.float32)
        key, passenger = self.todo[0]
        floor, direction = key
        lobby = floor == 0
        down = direction < 0
        size = sum(k == key for k, _ in self.todo)
        result = []
        for c in self.cars:
            pred = 1.0 if self.recent_down > 0.62 else 0.5
            _, waiting, riding, duration = forecast(c, self.t, pred=pred)
            self.potential += waiting
            eta, w, r, total = forecast(c, self.t, key, pred)
            delay = w - waiting
            ride = r - riding
            ages = [self.t - v[0] for q in c.calls.values() for v in q]
            # An interpretable initial bid. A neural residual can overturn this ranking.
            prior = eta * size + 0.85 * delay + 0.1 * ride + 0.2 * (total - duration)
            result.append(
                (
                    -prior / SCALE,
                    eta / SCALE,
                    delay / SCALE,
                    ride / 48,
                    (total - duration) / SCALE,
                    len(c.onboard) / 6,
                    len(c.calls) / 4,
                    len(ages) / 6,
                    abs(floor - c.p) / 7,
                    c.d != direction,
                    not (c.calls or c.onboard),
                    (floor - c.p) * c.d < 0,
                    c.moving,
                    c.p / 7,
                    lobby,
                    floor / 7,
                    down,
                    max(ages, default=0) / 60,
                    sum(ages) / max(len(ages), 1) / 40,
                    (self.t - passenger[0]) / 60,
                    waiting / 120,
                    duration / 48,
                    size / 6,
                    lobby * eta / SCALE,
                    down * eta / SCALE,
                    down * len(c.calls) / 4,
                    self.recent_lobby,
                    self.recent_down,
                )
            )
        return np.asarray(result, dtype=np.float32)
