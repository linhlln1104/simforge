"""Cross-check each simulated tray using explicit expiry dates and an independent ledger."""

import argparse
import csv
import math
from pathlib import Path

from core.report import write_table
from simforge.inventory_control.env import DAYS, TEST, batch, simulate
from simforge.inventory_control.experiment import OUTPUT, POLICY, controllers


def ledger(models, rows):
    if [int(r["case"]) for r in rows] != list(TEST):
        raise ValueError("Expected the complete bakery scorecard in order")
    schedules = [batch([k]) for k in TEST]
    summary = []
    for method, weights in models.items():
        previous = expired = discarded = miss = arrivals = orders = holding = final_loss = 0
        for row, schedule in zip(rows, schedules, strict=True):
            stock = []
            log = simulate(schedule, weights, trace=True)[-1]
            cost = 0
            for day, r in enumerate(log, 1):
                assert stock.count(day) == r["old"] and stock.count(day + 1) == r["recent"]
                stock.extend([day + 2] * r["order"])
                short = max(0, r["demand"] - len(stock))
                del stock[: r["demand"]]
                due = stock.count(day)
                del stock[:due]
                close = len(stock) if day == DAYS else 0
                if day == DAYS:
                    stock.clear()
                    final_loss += short
                expired += due
                discarded += close
                miss += short
                arrivals += r["demand"]
                orders += r["order"]
                holding += len(stock)
                cost += r["order"] + 0.12 * len(stock) + 0.6 * (due + close) + 6 * short
                assert (
                    short == r["lost"] and r["wasted"] == due + close and len(stock) == r["carry"]
                )
                assert math.isclose(cost, r["total"])
                if day == DAYS - 1:
                    previous += cost
            assert math.isclose(cost / DAYS, float(row[method]))
            assert sum(r["wasted"] for r in log) == int(row[method + "_waste"])
            assert sum(r["order"] for r in log) == int(row[method + "_buy"])
            assert sum(r["demand"] for r in log) == int(row["demand"])
            rate = sum(r["sold"] for r in log) / int(row["demand"])
            assert math.isclose(rate, float(row[method + "_fill"]))
        assert arrivals - miss + expired + discarded == orders
        summary.append(
            {
                "method": method,
                "cost_to_day55_mean": previous / len(rows),
                "expired": expired,
                "forced": discarded,
                "unserved": miss,
                "day56_unserved": final_loss,
                "demand": arrivals,
                "ordered": orders,
                "held_tray_days": holding,
            }
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "evaluation")
    parser.add_argument("--policy", type=Path, default=POLICY)
    args = parser.parse_args()
    with (args.output_dir / "cases.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    records = ledger(controllers(args.policy), rows)
    print(write_table(args.output_dir / "ledger.csv", records))


if __name__ == "__main__":
    main()
