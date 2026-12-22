import math
from collections import deque
from pathlib import Path
from statistics import mean

from core import benchmark
from core.bundle import load_bundle
from simforge.queue_autoscaling.baselines import CALIBRATION, Backlog, Utilization
from simforge.queue_autoscaling.env import GROUPS, PERIOD, bound, demand, simulate
from simforge.queue_autoscaling.evaluate import run_cases, summarize
from simforge.queue_autoscaling.experiment import HOLD, POLICY, Agent, episode
from simforge.queue_autoscaling.train import TRAIN, VALID


def test_bound():
    assert [bound(v) for v in (-1, 3, 500)] == [1, 3, 32]


def test_warmup_billed_for_two_decisions():
    metrics, trace = simulate(demand(1000), lambda *s: 12, True, True)
    assert [(f["active"], f["boot"]) for f in trace[:4]] == [
        (8, 0),
        (8, 4),
        (8, 4),
        (12, 0),
    ]
    assert metrics["cost"] == PERIOD * (8 + 12 * (len(trace) - 1))


def test_calls_only_observable_state():
    saved = []

    def policy(*obs):
        saved.append(obs)
        return 8

    _, trace = simulate(demand(1000), policy, True, True)
    for obs, f in zip(saved, trace, strict=True):
        active, booting, work, queued, rate, _avg, _trend, oldest = obs
        assert active == f["active"] and booting == f["boot"]
        assert work <= active * 5 and queued == f["seen"] - f["done"]
        assert rate == f["arrivals"] / 5 and oldest == f["oldest"]


def test_deadlines_and_drain_independent():
    d = demand(1102)
    metrics, trace = simulate(d, lambda *s: 1, True, True)
    q = deque()
    latencies = []
    t = 0
    assert metrics["seconds"] > 1200 and metrics["violation"]
    assert metrics["cost"] == sum(f["active"] + f["boot"] for f in trace) * PERIOD
    for f in trace:
        for _ in range(5):
            if t < len(d.arrivals):
                q.extend([t] * d.arrivals[t])
            for _ in range(min(len(q), f["active"])):
                latencies.append((t + 1 - q.popleft()) * 3)
            t += 1
        assert f["queued"] == len(q)
        assert f["done"] == len(latencies)
    assert not q and len(latencies) == metrics["n"] == sum(d.arrivals)
    assert metrics["p95"] == sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1]
    assert metrics["late"] == sum(v > 90 for v in latencies)
    assert metrics["mean_latency"] == mean(latencies)
    assert simulate(d, lambda *s: 1)[1]


def test_stabilization():
    policy = Utilization(0.5, 2)
    assert [policy(8, 0, x, 0, 0, 0, 0, 0) for x in (30, 20, 10, 10)] == [12, 12, 12, 8]
    assert Backlog(20, 0.5, 1)(10, 2, 30, 60, 5, 6, 1, 15) == 6


def test_seed_and_policy_repeatability():
    a = demand(1128)
    demand.cache_clear()
    b = demand(1128)
    assert a.arrivals == b.arrivals and a.arrivals != demand(1132).arrivals
    params = [0.5, 0.45, 0.45, 0.2, 0.0, 0.2, 0.0, 0.0]
    p = simulate(a, Agent(*params), True, True)
    assert p == simulate(b, Agent(*params), True, True)


def test_negative_reward_includes_worker_cost():
    def cst(*args):
        return 32

    d = demand(1220)
    reward, bad, cost = simulate(d, cst)
    assert not bad
    assert reward == -cost / 1000
    assert cost == simulate(d, cst, True)[0]["cost"]


def test_split_and_traffic_controls():
    pools = (TRAIN, VALID, CALIBRATION, HOLD)
    assert len(set().union(*pools)) == sum(map(len, pools))
    for case in HOLD:
        assert demand(case) == demand(case, GROUPS[case % 4])
    assert demand(42, "flash").arrivals != demand(42, "double").arrivals


def test_locked_scorecard():
    params = load_bundle(POLICY)
    assert params["b1"] == [0.7, 2] and params["b2"] == [30, 0.5, 1]
    rows = run_cases(params)
    details = summarize(rows)
    assert len(rows) == 48
    assert all(d["requests"] == 139977 and d["late"] == 0 for d in details.values())
    assert details["b1"]["violations"] == [90018, 90046]
    assert all(not d["violations"] for k, d in details.items() if k != "b1")
    report = benchmark.summarize(rows, unit="worker-seconds", details=details)
    assert report["joint"] == [] and not report["passed"]
    assert report["methods"]["b2"]["mean"] == 9450
    assert benchmark.markdown(report).strip() in Path(__file__).with_name("README.md").read_text(
        encoding="utf8"
    )


def test_two_peak_replay():
    src = demand(90027, "double")
    params = load_bundle(POLICY)
    for key, cost, p95, peak in (("s22", 9870, 48, 254), ("b2", 9540, 54, 269)):
        row, trace = episode(src, key, params, record=True)
        assert row["cost"] == cost and row["p95"] == p95
        assert max(f["queued"] for f in trace) == peak
        assert trace[-1]["done"] == trace[-1]["seen"] == 2905
        assert trace[-1]["boot"] == 0 and trace[-1]["queued"] == 0
