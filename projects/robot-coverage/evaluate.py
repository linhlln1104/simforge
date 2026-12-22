"""Replay all held-out maps under the three frozen CEM policies and both heuristics."""

import argparse
from pathlib import Path

from core.benchmark import publish
from simforge.robot_coverage.env import BUDGET, GROUPS, HELD, episode, floorplan
from simforge.robot_coverage.experiment import OUTPUT, POLICY, policies


def run_cases(path=POLICY, cases=HELD):
    controllers = policies(path)
    rows = []
    for case in cases:
        scene = floorplan(case)
        results = {name: episode(scene, key) for name, key in controllers.items()}
        rows.append(
            dict(
                case=case,
                group=GROUPS[case % len(GROUPS)],
                **{name: v.missed for name, v in results.items()},
                reachable=scene[1],
                **{name + "_energy": v.energy for name, v in results.items()},
                **{name + "_clean": v.covered for name, v in results.items()},
                docked=sum(v.docked for v in results.values()),
                violations=sum(not v.docked or v.energy > BUDGET for v in results.values()),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "evaluation")
    args = parser.parse_args()
    rows = run_cases(args.policy)
    violations = sum(r["violations"] for r in rows)
    publish(
        args.output_dir,
        rows,
        unit="%",
        details={
            "energy_budget": BUDGET,
            "docked": sum(r["docked"] for r in rows),
            "violations": violations,
        },
        service_ok=violations == 0,
    )


if __name__ == "__main__":
    main()
