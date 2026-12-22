"""Headless two-car elevator simulator. Each decision assigns one new hall call to a car."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache

import gymnasium as gym
import numpy as np

FLOORS = 8
CAP = 6
DOORS = 4
MOVE = 2
DURATION = 480
GROUPS = ("up", "down", "mixed", "reversal")
SEEDS = (11, 22, 33)
COUNTS = 16


@lru_cache(256)
def arrivals(seed, group=None, intensity=1.0):
    rng = random.Random(seed)
    kind = seed % 4 if group is None else GROUPS.index(group)
    rate = rng.uniform(0.135, 0.23) * intensity
    out = defaultdict(list)
    for t in range(DURATION):
        if rng.random() > rate * (1.35 if t % 120 < 55 else 0.70):
            continue
        for _ in range(1 + int(rng.random() < 0.17)):
            mode = int(t >= 240) if kind == 3 else kind
            if mode in (0, 1) and rng.random() < 0.78:
                a, b = 0, rng.randrange(1, FLOORS)
                if mode == 1:
                    a, b = b, a
            else:
                a, b = rng.sample(range(FLOORS), 2)
            out[t].append((a, b))
    return dict(out)


def button(a, b):
    return (a, 1 if b > a else -1)


@dataclass
class Car:
    p: int
    d: int
    due: int = 0
    moving: bool = False
    onboard: list = field(default_factory=list)
    calls: dict = field(default_factory=dict)
    stops: int = 0


def service(p, d, dests, buttons):
    """Collective directional sweep. Nonempty calls in either direction extend a sweep."""
    ahead = any((v - p) * d > 0 for v in dests) or any((f - p) * d > 0 for f, _ in buttons)
    if (p, d) in buttons and len(dests) < CAP:
        return d, True
    if not ahead:
        d = -d
        if (p, d) in buttons and len(dests) < CAP:
            return d, True
    return d, False


def forecast(c, t, extra=None, pred=0.5):
    # Neither the forecaster nor the policy ever sees where waiting passengers are going.
    p, d, secs = c.p, c.d, max(0, c.due - t)
    dests = [v[2] for v in c.onboard]
    calls = {key: len(v) for key, v in c.calls.items()}
    if extra is not None:
        calls[extra] = 1
    served = set()
    call_wait = ride = pickup = 0
    while dests or calls:
        dropped = dests.count(p)
        if dropped:
            # Only riders already on board count toward ride time, not hypothetical pickups.
            ride += sum(v[2] == p for v in c.onboard) * secs if p not in served else 0
            served.add(p)
            dests = [v for v in dests if v != p]
        d, take = service(p, d, dests, calls)
        if take:
            key = p, d
            num = min(calls[key], CAP - len(dests))
            if key == extra:
                pickup = secs
            else:
                call_wait += secs * num
            calls[key] -= num
            if not calls[key]:
                del calls[key]
            remaining = FLOORS - 1 - p if d > 0 else p
            assumed = p + d * max(1, round(pred * remaining))
            dests.extend([assumed] * num)
        if take or dropped:
            secs += DOORS
        else:
            p += d
            secs += MOVE
        assert secs < 6000 and 0 <= p < FLOORS
    return pickup, call_wait, ride, secs


def bid(c, t, key, pred=0.5):
    old = forecast(c, t, None, pred)
    eta, call, ride, total = forecast(c, t, key, pred)
    f, d = key
    return (
        eta,
        call - old[1],
        ride - old[2],
        total - old[3],
        len(c.onboard),
        len(c.calls),
        sum(map(len, c.calls.values())),
        abs(f - c.p),
        int(c.d != d),
        int(not (c.calls or c.onboard)),
        int((f - c.p) * c.d < 0),
        int(f == 0) * eta,
        int(f == 0) * len(c.calls),
        int(f != 0) * abs(c.p),
        int(d < 0) * eta,
        int(c.moving),
    )


class Lift(gym.Env):
    def __init__(self, pred=0.5, group=None, intensity=1.0):
        self.group = group
        self.intensity = intensity
        self.pred = pred
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(-1e6, 1e6, (COUNTS,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        seed = seed if seed is not None else int(self.np_random.integers(8000))
        self.schedule = arrivals(seed, self.group, self.intensity)
        self.total = sum(map(len, self.schedule.values()))
        if not self.total:
            raise ValueError("The schedule must have passengers")
        self.cars = [Car(0, 1), Car(7, -1)]
        self.t = 0
        self.todo = []
        self.waits = []
        self.journey = []
        self.frames = [] if options and options.get("record") else None
        self.cost = 0
        self.awaiting = 0
        self.tick_start = True
        self.done = False
        self.advance()
        return self.obs(), {}

    def obs(self):
        if self.done:
            return np.zeros(COUNTS, dtype=np.float32)
        key = self.todo[0][0]
        a, b = [bid(c, self.t, key, self.pred) for c in self.cars]
        return np.subtract(a, b, dtype=np.float32)

    def advance(self):
        while True:
            if self.tick_start:
                for a, b in self.schedule.get(self.t, ()):
                    key = button(a, b)
                    self.awaiting += 1
                    customer = (self.t, a, b)
                    owner = next((c for c in self.cars if key in c.calls), None)
                    if owner is not None:
                        owner.calls[key].append(customer)
                    else:
                        self.todo.append((key, customer))
                self.tick_start = False
            while self.todo:
                key, v = self.todo[0]
                owner = next((c for c in self.cars if key in c.calls), None)
                if owner is None:
                    return
                owner.calls[key].append(v)
                self.todo.pop(0)
            self.tick_start = True
            for car in self.cars:
                if car.due <= self.t:
                    self.visit(car)
            if self.frames is not None:
                self.frames.append(self.snapshot())
            self.cost += self.awaiting
            self.t += 1
            if self.t >= DURATION and len(self.journey) == self.total:
                self.done = True
                assert self.awaiting == 0 and sum(self.waits) == self.cost
                assert len(self.waits) == self.total
                return
            assert self.t < 10000

    def visit(self, c):
        p = c.p
        c.moving = False
        exited = [v for v in c.onboard if v[2] == p]
        if exited:
            self.journey.extend(self.t - v[0] for v in exited)
            c.onboard = [v for v in c.onboard if v[2] != p]
        if not (c.calls or c.onboard or exited):
            return
        c.d, take = service(p, c.d, [v[2] for v in c.onboard], c.calls)
        if take:
            key = p, c.d
            q = c.calls[key]
            n = min(len(q), CAP - len(c.onboard))
            self.waits.extend(self.t - v[0] for v in q[:n])
            self.awaiting -= n
            c.onboard.extend(q[:n])
            del q[:n]
            del c.calls[key]
            # The car leaves full. Keep the original request times and dispatch the
            # remaining hall call again on the next tick, ahead of newer arrivals.
            self.todo.extend((key, customer) for customer in q)
        if exited or take:
            c.stops += 1
            c.due = self.t + DOORS
        else:
            c.p += c.d
            c.due = self.t + MOVE
            c.moving = True
        assert 0 <= c.p < FLOORS and len(c.onboard) <= CAP

    def snapshot(self):
        cars = []
        for c in self.cars:
            pos = c.p - c.d * (c.due - self.t) / MOVE if c.moving else c.p
            cars.append(
                (
                    pos,
                    c.d,
                    len(c.onboard),
                    c.due > self.t and not c.moving,
                    [(p, d, len(q)) for (p, d), q in c.calls.items()],
                )
            )
        return (
            self.t,
            cars,
            len(self.journey),
            self.awaiting,
            self.cost + self.awaiting,
            self.total,
            [key for key, _ in self.todo],
        )

    def step(self, action):
        if self.done or not self.action_space.contains(action):
            raise ValueError("Expected a valid dispatch decision and car 0 or 1")
        key, v = self.todo.pop(0)
        self.cars[int(action)].calls[key] = [v]
        old = self.cost
        self.advance()
        return self.obs(), float(old - self.cost), self.done, False, {}
