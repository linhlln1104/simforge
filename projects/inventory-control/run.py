"""Compare a CEM bakery controller to a conventional stock target on one schedule."""

from pathlib import Path

from core.demo import Demo, run_cli
from core.runner import RunResult, replay
from simforge.inventory_control.baselines import LABELS
from simforge.inventory_control.env import GROUPS, SEEDS
from simforge.inventory_control.experiment import POLICY, PROJECT, UNIT, paired
from simforge.inventory_control.render import frames


def simulate(
    *,
    case: int,
    group: str,
    seed: int,
    baseline: str,
    output_dir: Path,
    policy: Path = POLICY,
    fps: int = 12,
) -> RunResult:
    if group not in GROUPS or baseline not in LABELS or seed not in SEEDS:
        raise ValueError("Unknown scenario, baseline or training seed")
    scenario = {"case": case, "group": group, "seed": seed, "baseline": baseline}
    (agent, left), (rule, right) = paired(**scenario, policy=policy)
    video = frames(left, right, **scenario, fps=fps)
    return replay(output_dir, video, fps, scenario, [agent, rule])


DEMO = Demo(
    project=PROJECT,
    title="Bakery inventory",
    description=(
        "Order tomorrow's trays every evening. After 56 days, compare purchasing, holding, "
        "disposal and stockout costs on the same demand schedule."
    ),
    groups={
        "steady": "Steady demand",
        "weekend": "Weekend peaks",
        "promotion": "Promotions",
        "level-shift": "Mid-season level shift",
    },
    baselines={"b1": "Calendar target", "b2": "Age-aware target"},
    metrics={
        "cost": "Cost per day",
        "demand": "Demand (trays)",
        "lost": "Unserved (trays)",
        "waste": "Discarded (trays)",
        "fill_pct": "Fill rate (%)",
    },
    objective="cost",
    unit=UNIT,
    simulate=simulate,
)


if __name__ == "__main__":
    run_cli(DEMO)
