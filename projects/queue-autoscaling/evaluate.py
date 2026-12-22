"""Score all five policies on the exact 48 schedules used by the original pilot."""

import argparse
from pathlib import Path
from statistics import mean

from core.benchmark import publish
from core.bundle import load_bundle
from simforge.queue_autoscaling.env import demand
from simforge.queue_autoscaling.experiment import HOLD, METHODS, OUTPUT, POLICY, episode


def run_cases(params, cases=HOLD):
    rows = []
    for case in cases:
        scenario = demand(case)
        row = {"case": case, "group": scenario.group}
        extra = {}
        for method in METHODS:
            metrics, _ = episode(scenario, method, params)
            row[method] = metrics["cost"]
            extra.update(
                {method + "_" + k: v for k, v in metrics.items() if k not in ("cost", "method")}
            )
        rows.append(row | extra)
    return rows


def summarize(rows):
    details = {}
    for key in METHODS:
        details[key] = dict(
            requests=sum(row[key + "_n"] for row in rows),
            mean_p95=mean(row[key + "_p95"] for row in rows),
            max_p95=max(row[key + "_p95"] for row in rows),
            late=sum(row[key + "_late"] for row in rows),
            violations=[row["case"] for row in rows if row[key + "_violation"]],
        )
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "evaluation")
    args = parser.parse_args()
    rows = run_cases(load_bundle(args.policy))
    details = summarize(rows)
    service_ok = not any(details[k]["violations"] for k in METHODS[2:])
    publish(args.output_dir, rows, unit="worker-seconds", details=details, service_ok=service_ok)
    for name, stats in details.items():
        print(name, stats)


if __name__ == "__main__":
    main()
