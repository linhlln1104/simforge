"""Score the three frozen CEM policies and both calibrated rules on 48 paired schedules."""

import argparse
from pathlib import Path
from statistics import mean

from core.benchmark import publish
from core.report import write_table
from simforge.inventory_control.audit import ledger
from simforge.inventory_control.env import FILL_MIN, FLOOR, GROUPS, METHODS, TEST, batch, simulate
from simforge.inventory_control.experiment import OUTPUT, POLICY, UNIT, controllers


def score(models):
    data = batch(TEST)
    cost, fill, waste, orders, _ = simulate(data, [models[m] for m in METHODS])
    rows = []
    for j, case in enumerate(TEST):
        row = {
            "case": case,
            "group": GROUPS[case % len(GROUPS)],
            "demand": int(data[1][:, j].sum()),
        }
        for i, name in enumerate(METHODS):
            row[name] = float(cost[i, j])
            row[name + "_fill"] = float(fill[i, j])
            row[name + "_waste"] = int(waste[i, j])
            row[name + "_buy"] = int(orders[i, j])
        rows.append(row)
    return rows


def service(rows):
    result = {}
    for name in METHODS:
        fills = [r[name + "_fill"] for r in rows]
        result[name] = {
            "mean_fill": mean(fills),
            "minimum_fill": min(fills),
            "mean_waste": mean(r[name + "_waste"] for r in rows),
        }
    passed = all(m["mean_fill"] >= FILL_MIN and m["minimum_fill"] >= FLOOR for m in result.values())
    return result, passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "evaluation")
    parser.add_argument("--policy", type=Path, default=POLICY)
    args = parser.parse_args()
    models = controllers(args.policy)
    rows = score(models)
    details, passed = service(rows)
    totals = ledger(models, rows)
    write_table(args.output_dir / "ledger.csv", totals)
    publish(
        args.output_dir,
        rows,
        unit=UNIT,
        details={"service": details, "ledger": totals},
        service_ok=passed,
    )


if __name__ == "__main__":
    main()
