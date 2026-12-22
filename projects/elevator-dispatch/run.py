"""Render Double DQN alongside a conventional dispatch controller."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import yaml

from core.cli import replay_parser
from core.config import RunConfig, load_config
from core.runner import RunResult, replay
from simforge.elevator_dispatch import render
from simforge.elevator_dispatch.baselines import LABELS
from simforge.elevator_dispatch.env import GROUPS, SEEDS
from simforge.elevator_dispatch.experiment import POLICY, episode, network

CONFIG = Path(__file__).with_name("config.yaml")


@dataclass(frozen=True)
class Config(RunConfig):
    group: str = "mixed"
    intensity: float = 1.0
    baseline: str = "b2"

    def __post_init__(self):
        super().__post_init__()
        if self.group not in GROUPS or self.seed not in SEEDS or self.baseline not in LABELS:
            raise ValueError("Unknown traffic group, training seed or controller")
        if not 0.5 <= self.intensity <= 1.3:
            raise ValueError("Traffic intensity must be between 0.5 and 1.3")


def simulate(
    *,
    case: int,
    group: str,
    intensity: float,
    seed: int,
    baseline: str,
    output_dir: Path,
    policy: Path = POLICY,
    fps: int = 10,
) -> RunResult:
    cfg = Config(case, seed, policy, output_dir, fps, group, intensity, baseline)
    scenario = {"case": case, "group": group, "intensity": intensity}
    agent, left = episode(
        **scenario, method=f"s{seed}", model=network(cfg.policy, seed), record=True
    )
    rule, right = episode(**scenario, method=baseline, record=True)
    if agent["n"] != rule["n"]:
        raise RuntimeError("Passenger count differs between controllers")
    frames = render.frames(
        left, right, case=case, group=group, seed=seed, opponent=LABELS[baseline]
    )
    return replay(
        output_dir, frames, fps, scenario | {"seed": seed, "baseline": baseline}, [agent, rule]
    )


def main():
    parser = replay_parser(__doc__, CONFIG)
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--intensity", type=float)
    parser.add_argument("--baseline", choices=LABELS)
    options = vars(parser.parse_args())
    try:
        cfg = load_config(options.pop("config"), Config, **options)
        start = perf_counter()
        result = simulate(**vars(cfg))
    except (ValueError, TypeError, OSError, yaml.YAMLError, KeyError) as exc:
        parser.error(str(exc))
    for row in result.table:
        print(
            f"{row['method']}: {row['n']} riders | mean wait {row['wait']:.3f} s "
            f"| p95 {row['p95']} s | max {row['peak']} s"
        )
    print(f"Saved {result.frames} frames, JSON and CSV in {perf_counter() - start:.2f} s")
    for path in (result.video_path, result.summary_path, result.table_path):
        print(path)


if __name__ == "__main__":
    main()
