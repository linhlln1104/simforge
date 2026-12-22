"""Verify the transition, replay, controller inputs and published ledger without training."""

from itertools import product

import numpy as np
import pytest

from core.benchmark import markdown, summarize
from simforge.inventory_control.audit import ledger
from simforge.inventory_control.baselines import PARAMS
from simforge.inventory_control.env import (
    DAYS,
    DEV,
    GROUPS,
    METHODS,
    TEST,
    batch,
    simulate,
    transition,
)
from simforge.inventory_control.evaluate import score, service
from simforge.inventory_control.experiment import PROJECT, UNIT, controllers, encode, paired
from simforge.inventory_control.observations import MAX_ORDER
from simforge.inventory_control.render import frames


def test_small_shelves_exhaustively():
    for old, recent, new, ask, close in product(
        range(4), range(4), range(4), range(12), [False, True]
    ):
        stock = [1] * old + [2] * recent + [3] * new
        leftover = stock[ask:]
        spoiled = len(leftover) if close else leftover.count(1)
        lost = max(ask - len(stock), 0)
        expected = (0, 0) if close else (leftover.count(2), leftover.count(3))
        carry, fresh, waste, short, cost = transition(old, recent, new, ask, close)
        assert (carry, fresh) == expected
        assert (waste, short) == (spoiled, lost)
        assert cost == pytest.approx(new + 0.12 * sum(expected) + 0.6 * spoiled + 6 * lost)


def test_no_lookahead():
    for w in controllers().values():
        forecast, actual = batch([1345])
        first = simulate((forecast, actual), w, True)[-1]
        actual[7:, 0] += 15
        second = simulate((forecast, actual), w, True)[-1]
        assert first[:7] == second[:7]
        assert first[7]["order"] == second[7]["order"]


def test_single_and_batch_equivalence():
    params = controllers()
    data = batch(range(20001, 20005))
    again = batch(range(20001, 20005))
    assert all(np.array_equal(a, b) for a, b in zip(data, again, strict=True))
    costs, fills, waste, orders, _ = simulate(data, list(params.values()))
    for j in range(4):
        for i, w in enumerate(params.values()):
            log = simulate(batch([20001 + j]), w, True)[-1]
            assert len(log) == DAYS and log[-1]["carry"] == 0
            assert all(0 <= f["order"] <= MAX_ORDER for f in log)
            sold = sum(f["sold"] for f in log)
            assert sold + waste[i, j] == orders[i, j]
            assert sold / sum(f["demand"] for f in log) == pytest.approx(fills[i, j])
            assert log[-1]["total"] / DAYS == pytest.approx(costs[i, j])


def test_no_stock_has_penalty():
    assert transition(0, 0, 0, 4, False)[-1] == 24
    assert transition(0, 0, 4, 4, False)[-1] == 4


def test_groups_and_large_orders():
    assert len({batch([42], g)[1].tobytes() for g in GROUPS}) == 4
    (agent, left), (rule, right) = paired(42, "promotion", 11, "b2")
    assert agent["demand"] == rule["demand"] == 1160
    assert (agent["lost"], agent["waste"]) == (2, 0)
    assert (rule["lost"], rule["waste"]) == (1, 2)
    day = next(i for i, r in enumerate(left) if r["order"] == 55)
    # Place a day at the order cap first to exercise its layout with no encoding or video I/O.
    img = next(frames(left[day:], right[day:], case=42, group="promotion", seed=11, baseline="b2"))
    assert img.dtype == np.uint8 and img.shape == (780, 1280, 3)


def test_controller_validation(tmp_path):
    file = tmp_path / "policy.zip"
    agents = {k: v for k, v in controllers().items() if k not in PARAMS}
    agents["s22"] = []
    encode(file, agents)
    with pytest.raises(ValueError):
        controllers(file)


def test_frozen_ledger_and_scores():
    assert set(TEST).isdisjoint(DEV)
    models = controllers()
    rows = score(models)
    assert [r["case"] for r in rows] == list(TEST)
    _, passed = service(rows)
    report = summarize(rows, unit=UNIT, service_ok=passed)
    assert passed and not report["passed"] and not report["means_ok"]
    assert len(report["joint"]) == 14
    assert markdown(report).strip() in (PROJECT / "README.md").read_text(encoding="utf-8")
    totals = ledger(models, rows)
    assert [r["method"] for r in totals] == list(METHODS)
    assert [r["expired"] for r in totals] == [52, 67, 67, 56, 65]
    assert [r["forced"] for r in totals] == [299, 266, 213, 228, 200]
    assert all(r["demand"] == 42663 for r in totals)
    assert all(r["cost_to_day55_mean"] > totals[1]["cost_to_day55_mean"] for r in totals[2:])
