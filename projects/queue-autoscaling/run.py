"""Replay CEM and a conventional autoscaler on one common request trace."""

from pathlib import Path

from core.bundle import load_bundle
from core.demo import Demo, run_cli
from core.runner import RunResult, replay
from simforge.queue_autoscaling.baselines import LABELS
from simforge.queue_autoscaling.env import SEEDS, demand
from simforge.queue_autoscaling.experiment import POLICY, episode
from simforge.queue_autoscaling.render import frames


def simulate(
    *,
    case: int,
    group: str,
    seed: int,
    baseline: str,
    output_dir: Path,
    policy: Path = POLICY,
    fps: int = 10,
) -> RunResult:
    if seed not in SEEDS or baseline not in LABELS:
        raise ValueError("Unknown training seed or reference policy")
    params = load_bundle(policy)
    source = demand(case, group)
    agent, left = episode(source, f"s{seed}", params, record=True)
    rule, right = episode(source, baseline, params, record=True)
    rows = [agent, rule]
    video = frames(
        left, right, rows, case=case, group=group, seed=seed, opponent=LABELS[baseline], fps=fps
    )
    metadata = dict(case=case, group=group, seed=seed, baseline=baseline)
    return replay(output_dir, video, fps, metadata, rows)


DEMO = Demo(
    project=Path(__file__).resolve().parent,
    title="Queue autoscaling",
    description=(
        "Choose the number of workers every 15 seconds. A new worker needs a paid 30-second "
        "startup. Each case must keep P95 at or below 60 s, with at most 1% of requests over 90 s."
    ),
    groups={
        "steady": "Steady traffic",
        "peak": "Single peak",
        "flash": "Flash crowd",
        "double": "Double peak",
    },
    baselines={"b1": "Utilization target", "b2": "Backlog per worker"},
    metrics={
        "cost": "Worker-seconds",
        "n": "Requests",
        "p95": "P95 (s)",
        "late_pct": "Over 90 s (%)",
        "violation": "Violation (1 = yes)",
    },
    objective="cost",
    unit="worker-seconds",
    simulate=simulate,
)


if __name__ == "__main__":
    run_cli(DEMO)
