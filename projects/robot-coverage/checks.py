"""Small hand-computed cases and complete replay checks without training."""

import itertools

import pytest

from core.benchmark import markdown, summarize
from simforge.robot_coverage.baselines import nearest, zigzag
from simforge.robot_coverage.env import (
    BUDGET,
    GROUPS,
    HELD,
    HOME,
    W,
    episode,
    floorplan,
    scan,
    shortest_frontiers,
    travel,
)
from simforge.robot_coverage.evaluate import run_cases
from simforge.robot_coverage.experiment import PROJECT, learned, policies


@pytest.fixture(scope="module")
def benchmark():
    return run_cases()


def test_results_match_readme(benchmark):
    result = summarize(benchmark, unit="%")
    assert markdown(result).strip() in (PROJECT / "README.md").read_text(encoding="utf-8")
    assert len(result["joint"]) == 3
    assert not result["passed"] and not result["means_ok"]
    assert all(row["docked"] == 5 and not row["violations"] for row in benchmark)


def test_group_controls():
    for index, name in enumerate(GROUPS):
        assert floorplan(index) == floorplan(index, name)
    assert len({floorplan(42, name)[0] for name in GROUPS}) == len(GROUPS)
    with pytest.raises(ValueError):
        floorplan(42, "invalid")


def test_turn_cost_and_invalid_weights():
    assert travel(HOME, 0, [HOME + 1, HOME + 2, HOME + 1, HOME]) == (5, -1)
    with pytest.raises(ValueError):
        learned([0.0] * 16)
    with pytest.raises(ValueError):
        learned([float("inf")] * 17)


def test_local_sensor():
    cells = {HOME, HOME + 1, HOME + 2, HOME + 3, HOME - W * 2}
    obs = {}
    scan(HOME, cells, obs)
    assert obs[HOME + 2] and HOME + 3 not in obs
    assert not obs[HOME - W] and HOME - 2 * W not in obs
    assert shortest_frontiers(HOME, {HOME}, obs) == [(HOME + 1,)]


def test_limits_and_ties():
    assert zigzag(0, 0, 0.5)((0, 1, 1, 0, 0)) > zigzag(0, 0, 0.5)((0, 1, 0, 0, 0))
    s = nearest(2, 0)
    assert s((0, 0, 0, 0, 1, 1, 1, 0)) > s((1, 0, 0, 0, 1, 1, 1, 1))
    assert episode(({HOME}, 1), s).missed == 0
    r = episode(({HOME, HOME + 1, HOME + 2}, 3), s)
    assert r.docked and r.energy == 5 and r.moves == 4 and r.missed == 0


def test_repeated():
    a = floorplan(1000)
    assert a == floorplan(1000)
    assert episode(a, nearest(2, 1), True) == episode(a, nearest(2, 1), True)


def test_split():
    assert len({floorplan(i)[0] for i in HELD}) == 48
    assert {floorplan(i)[0] for i in HELD}.isdisjoint(
        {floorplan(i)[0] for i in [*range(400, 1032), *range(2000, 2064)]}
    )


@pytest.mark.parametrize("name", ["b1", "b2", "s11", "s22", "s33"])
def test_replay_matches_scores_and_constraints(name, benchmark):
    key = policies()[name]
    rows = benchmark
    assert len(rows) == 48
    for row in rows:
        scene = floorplan(int(row["case"]))
        r = episode(scene, key, True)
        steps = [q[0] for q in r.trace]
        assert steps[0] == steps[-1] == HOME
        assert set(steps) <= scene[0]
        assert len(set(steps)) == row[name + "_clean"]
        assert r.missed == float(row[name])
        directions = []
        for prev, next_ in zip(r.trace[:-1], r.trace[1:], strict=True):
            assert next_[0] in prev[2]
            assert abs(prev[0] % W - next_[0] % W) + abs(prev[0] // W - next_[0] // W) == 1
            directions.append(next_[0] - prev[0])
        cost = len(directions) + sum(a != b for a, b in itertools.pairwise(directions))
        assert cost == r.energy == row[name + "_energy"] <= BUDGET
