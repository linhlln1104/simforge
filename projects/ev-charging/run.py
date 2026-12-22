"""Replay a learned allocation and a fixed rule on identical EV arrivals."""

from pathlib import Path

from core.demo import Demo, run_cli
from core.runner import RunResult, replay
from simforge.ev_charging.baselines import LABELS
from simforge.ev_charging.env import SEEDS
from simforge.ev_charging.experiment import POLICY, PROJECT, episode, policies
from simforge.ev_charging.render import frames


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
    params = policies(policy)
    agent, left = episode(case, group, f"s{seed}", params)
    rule, right = episode(case, group, baseline, params)
    video = frames(left, right, case=case, group=group, seed=seed, opponent=LABELS[baseline])
    metadata = dict(case=case, group=group, seed=seed, baseline=baseline)
    return replay(output_dir, video, fps, metadata, [agent, rule])


DEMO = Demo(
    project=PROJECT,
    title="EV charging",
    description=(
        "Four charging bays share a limited power supply. Every 5 minutes, allocate power "
        "to minimize the energy still missing when each vehicle departs."
    ),
    groups={
        "steady": "Steady arrivals",
        "rush": "Rush hour",
        "derating": "Mid-session derating",
        "mixed-priority": "Mixed priority",
    },
    baselines={"b1": "Earliest departure (EDF)", "b2": "Least slack (LLF)"},
    metrics={
        "shortfall": "Shortfall (kWh)",
        "met": "Requests met",
        "n": "Vehicles",
        "worst": "Largest single shortfall (kWh)",
        "cost": "Cost",
    },
    objective="shortfall",
    unit="kWh",
    simulate=simulate,
)


if __name__ == "__main__":
    run_cli(DEMO)
