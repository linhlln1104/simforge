"""Render a robot and a reference policy on the same map and energy budget."""

from pathlib import Path

from core.demo import Demo, run_cli
from core.runner import RunResult, replay
from simforge.robot_coverage.env import BUDGET, SEEDS, episode, floorplan
from simforge.robot_coverage.experiment import POLICY, PROJECT, metrics, policies
from simforge.robot_coverage.render import frames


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
    if seed not in SEEDS or baseline not in ("b1", "b2"):
        raise ValueError("Unknown policy or baseline")
    scene = floorplan(case, group)
    keys = policies(policy)
    agent = f"s{seed}"
    left = episode(scene, keys[agent], record=True)
    right = episode(scene, keys[baseline], record=True)
    video = frames(
        left, right, floor=scene[0], seed=seed, case=case, group=group, baseline=baseline
    )
    metadata = dict(case=case, group=group, seed=seed, baseline=baseline, budget=BUDGET)
    return replay(
        output_dir, video, fps, metadata, [metrics(agent, left), metrics(baseline, right)]
    )


DEMO = Demo(
    project=PROJECT,
    title="Robot coverage",
    description=(
        "Two robots clean the same room. Each has 124 units of battery to cover the floor "
        "and return to its dock."
    ),
    groups={
        "furniture": "Furniture clusters",
        "partitions": "Partitions",
        "clutter": "Clutter",
        "rooms": "Connected rooms",
    },
    baselines={"b1": "Zigzag", "b2": "Nearest frontier"},
    metrics={
        "missed": "Missed (%)",
        "clean": "Cells cleaned",
        "reachable": "Reachable cells",
        "energy": "Battery used",
        "revisits": "Revisited cells",
    },
    objective="missed",
    unit="%",
    simulate=simulate,
)


if __name__ == "__main__":
    run_cli(DEMO)
