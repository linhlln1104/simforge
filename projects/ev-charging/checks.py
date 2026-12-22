"""Conservation, causality, replay and offline optimality checks. No training."""

from pathlib import Path

import numpy as np
import pytest

from core.benchmark import markdown, summarize
from core.bundle import load_bundle, save_bundle
from simforge.ev_charging import env as p
from simforge.ev_charging.audit import audit, optimum
from simforge.ev_charging.evaluate import run_cases
from simforge.ev_charging.experiment import POLICY, episode, policies
from simforge.ev_charging.render import frames


def test_independent_edf_and_llf():
    # Allocate one block at a time, with the same deterministic reverse-port tie rule.
    rng = np.random.default_rng(100)
    for _ in range(150):
        rate = rng.integers(2, 5, size=4)
        left = rng.integers(1, 17, size=4)
        need = rng.integers(0, 23, size=4)
        cap = int(rng.integers(3, 12))
        for method in ["b1", "b2"]:
            got = p.allocate(
                need[None, None], left[None], rate[None], np.array([cap]), method, None
            )[0, 0]
            expected = np.zeros(4, int)
            for _ in range(cap):
                ok = np.flatnonzero(expected < np.minimum(need, rate))
                if not len(ok):
                    break

                def key(j, left=left, need=need, expected=expected, rate=rate, method=method):
                    # Integer twelfths avoid roundoff when comparing fractions.
                    slack = left[j] * 12 - (need[j] - expected[j]) * (12 // rate[j])
                    return (left[j], slack, -j) if method == "b1" else (slack, left[j], -j)

                expected[min(ok, key=key)] += 1
            assert np.array_equal(got, expected)


def test_feasible_and_infeasible():
    arrivals = np.array([[[2, 3, 0, 0]], [[3, 0, 0, 0]]])
    left = (arrivals > 0).astype(int)
    for cap, expected in [(5, 0), (3, 0.50)]:
        data = (arrivals, left, left * 3, np.array([[cap], [cap]]), np.zeros((2, 1)))
        for method in p.METHODS:
            loss, _, _, _, frames = p.evaluate(data, method, np.ones(11), True)
            assert loss.item() == expected and frames[-1]["short_kwh"] == expected


def test_ledger_and_reproducibility():
    weights = load_bundle(POLICY)
    for case in range(1800, 1804):
        data = p.batch([case])
        assert all(np.array_equal(a, b) for a, b in zip(data, p.batch([case]), strict=True))
        for m in p.METHODS:
            short, _, _, bill, records = p.evaluate(data, m, weights.get(m), True)
            sent = 0
            price = 0.0
            due = 0
            for t, f in enumerate(records):
                k = sum(f["allocation"])
                assert k <= f["limit"]
                sent += k
                price += k * 0.25 * data[-1][t, 0]
                due += sum(n for n, d in zip(f["remaining"], f["slots"], strict=True) if d == 1)
            assert short.item() == due * 0.25 == (data[0].sum() - sent) * 0.25
            assert abs(bill.item() - price) < 1e-7


def test_laxity_precedes_deadline_even_by_one_twelfth():
    # At t=31 of case 90035, the third block for B has 2/3 step to spare.
    # This beats 3/4 for D, despite D leaving 11 steps earlier.
    got = p.allocate(
        np.array([[[20, 39, 11, 7]]]),
        np.array([[10, 13, 4, 2]]),
        np.array([[2, 3, 4, 4]]),
        np.array([7]),
        "b2",
        None,
    )
    np.testing.assert_array_equal(got[0, 0], [2, 3, 0, 2])


def test_group_override_changes_inputs_only_after_first_difference():
    for case, group in enumerate(p.GROUPS):
        a = p.batch([case])
        b = p.batch([case], group)
        assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    w = policies(POLICY)["s11"]
    a = p.batch([42], "derating")
    b = tuple(x.copy() for x in a)
    b[3][18:] = 0
    x = p.evaluate(a, "s11", w, True)[-1]
    y = p.evaluate(b, "s11", w, True)[-1]
    assert x[:18] == y[:18] and x[18:] != y[18:]


def test_episode_matches_departures_and_video():
    params = policies(POLICY)
    agent, left = episode(90011, "mixed-priority", "s11", params)
    rule, right = episode(90011, "mixed-priority", "b1", params)
    assert agent["n"] == rule["n"] == 37
    assert agent["shortfall"] == rule["shortfall"] == optimum(90011) == 30.5
    assert (agent["met"], rule["met"]) == (2, 18)
    assert (agent["worst"], rule["worst"]) == (1.75, 4)
    assert left[-1]["met"] == 2 and right[-1]["departed"] == 37
    settings = dict(case=90011, group="mixed-priority", seed=11, opponent="Earliest departure")
    first = next(frames(left, right, **settings))
    assert first.shape == (760, 1280, 3) and first.dtype == np.uint8
    right[7]["limit"] += 1
    with pytest.raises(ValueError, match="differ"):
        next(frames(left, right, **settings))


def test_reject_wrong_policy(tmp_path):
    path = tmp_path / "bad.zip"
    save_bundle(path, {"s11": [0.0] * 10})
    with pytest.raises(ValueError, match="eleven"):
        policies(path)


def test_certified_bounds_and_published_scores():
    rows = run_cases(POLICY)
    assert [row["case"] for row in rows] == list(range(90000, 90048))
    assert sum(row["n"] for row in rows) == 1342
    assert sum(row["kwh"] for row in rows) == 7419
    certificates = audit(rows)
    assert sum(c["offline_minimum_kwh_short"] > 0 for c in certificates) == 41
    assert (
        sum(c["best_baseline_kwh_short"] > c["offline_minimum_kwh_short"] for c in certificates)
        == 11
    )
    report = summarize(rows, unit="kWh/case")
    assert report["means_ok"] and len(report["joint"]) == 10 and not report["passed"]
    assert markdown(report).strip() in Path(__file__).with_name("README.md").read_text(
        encoding="utf-8"
    )
