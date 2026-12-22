"""Hand-computed rides and regression checks on development schedules."""

import numpy as np
import pytest

from simforge.elevator_dispatch import baselines, env
from simforge.elevator_dispatch.env import (
    CAP,
    COUNTS,
    DOORS,
    DURATION,
    FLOORS,
    MOVE,
    Car,
    Lift,
    bid,
    service,
)


def test_waiting_destinations_hidden():
    key = (1, 1)
    car = Car(0, 1, calls={key: [(10, 1, 7)]})
    first = bid(car, 10, (6, -1))
    car.calls[key][0] = (10, 1, 2)
    assert bid(car, 10, (6, -1)) == first


def test_observation_ignores_future_arrivals_and_new_call_destination(monkeypatch):
    def initial(schedule):
        monkeypatch.setattr(env, "arrivals", lambda *args, **kwargs: schedule)
        return Lift().reset(seed=1)[0]

    obs = initial({0: [(1, 4)], 1: [(0, 7)]})
    np.testing.assert_array_equal(obs, initial({0: [(1, 2)], 3: [(5, 2), (5, 3)]}))


def test_direction_and_capacity():
    assert service(2, 1, [7], [(2, -1)]) == (1, False)
    assert service(2, 1, [], [(2, -1)]) == (-1, True)
    assert service(2, 1, [7] * CAP, [(2, 1)]) == (1, False)


def test_final_arrival_served_after_horizon(monkeypatch):
    monkeypatch.setattr(env, "arrivals", lambda *args, **kwargs: {DURATION - 1: [(1, 4)]})
    lift = Lift()
    lift.reset(seed=0)
    obs, reward, done, truncated, _ = lift.step(0)
    assert done and not truncated
    assert reward == -MOVE and lift.waits == [MOVE]
    assert lift.journey == [MOVE + DOORS + 3 * MOVE]
    assert lift.t > DURATION
    np.testing.assert_array_equal(obs, np.zeros(COUNTS))
    with pytest.raises(ValueError):
        lift.step(0)


def test_invalid_car_preserves_hall_call():
    lift = Lift()
    lift.reset(seed=100)
    original = list(lift.todo)
    for number in (-1, 2):
        with pytest.raises(ValueError):
            lift.step(number)
        assert lift.todo == original


def test_traffic_controls():
    lift = Lift(group="down", intensity=0.5)
    lift.reset(seed=100)
    assert lift.schedule == env.arrivals(100, "down", 0.5)
    assert lift.schedule != env.arrivals(100, "down", 1.0)
    assert lift.schedule != env.arrivals(100, "up", 0.5)
    # Explicit controls match the automatic profile at unit intensity.
    assert env.arrivals(100) == env.arrivals(100, "up", 1.0)


def test_overflow_reassigned_before_newer_call(monkeypatch):
    schedule = {0: [(0, 7)] * (CAP + 1), 1: [(0, 3)]}
    monkeypatch.setattr(env, "arrivals", lambda *args, **kwargs: schedule)
    lift = Lift()
    lift.reset(seed=0)
    _, reward, done, _, _ = lift.step(0)
    # The seventh rider spent a second waiting before the eighth joined the queue.
    assert not done and lift.awaiting == 2 and len(lift.cars[0].onboard) == CAP
    assert reward == -1
    _, reward, done, _, _ = lift.step(1)
    travel = (FLOORS - 1) * MOVE
    assert done and reward == -2 * travel
    assert lift.waits == [0] * CAP + [1 + travel, travel]
    assert len(lift.journey) == CAP + 2


def test_baseline_costs_and_tie_break():
    w1, pred1 = baselines.PARAMS["b1"]
    w2, pred2 = baselines.PARAMS["b2"]
    assert (pred1, pred2) == (1.0, 0.75)
    obs = np.zeros(COUNTS, dtype=np.float32)
    assert baselines.action(obs, w1) == baselines.action(obs, w2) == 0
    # A is 2 s faster but carries 2 more riders. Only the ETA rule penalizes load.
    obs[0], obs[4] = -2, 2
    assert baselines.action(obs, w1) == 1 and baselines.action(obs, w2) == 0
    # A adds a second of waiting and six rider-seconds, exceeding its ETA advantage.
    obs[1], obs[2] = 1, 6
    assert baselines.action(obs, w2) == 1


@pytest.mark.parametrize(
    "case,eta,delay", [(100, 1007, 880), (101, 2161, 1947), (102, 1202, 853), (103, 4079, 4591)]
)
def test_original_rules_and_passenger_conservation(case, eta, delay):
    # Frozen total passenger-seconds from the reference simulator on four calibration cases.
    for rule, expected in (("b1", eta), ("b2", delay)):
        weights, pred = baselines.PARAMS[rule]
        lift = Lift(pred)
        obs, _ = lift.reset(seed=case, options={"record": True})
        rewards = 0
        while not lift.done:
            assert lift.observation_space.contains(obs)
            obs, reward, _, _, _ = lift.step(baselines.action(obs, weights))
            rewards += reward
        assert -rewards == sum(lift.waits) == expected
        assert lift.frames[-1][2] == lift.total and lift.frames[-1][3] == 0
        arrived = cost = 0
        for t, cars, delivered, waiting, accrued, n, pending in lift.frames:
            arrived += len(lift.schedule.get(t, ()))
            cost += waiting
            assert cost == accrued
            assert arrived == delivered + waiting + sum(c[2] for c in cars) <= n
            assert waiting == len(pending) + sum(q[2] for c in cars for q in c[4])
            assert all(0 <= c[0] <= FLOORS - 1 and 0 <= c[2] <= CAP for c in cars)
        assert cost == expected


def test_reset_reproducible():
    lift = Lift()
    first, _ = lift.reset(seed=91)
    lift.step(0)
    second, _ = lift.reset(seed=91)
    np.testing.assert_array_equal(first, second)
    assert lift.cost == 0 and not lift.waits
