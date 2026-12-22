"""Score all five controllers and certify the offline lower bound on each schedule."""

import argparse
from pathlib import Path
from statistics import mean

from core.benchmark import publish
from core.report import write_table
from simforge.ev_charging.audit import audit
from simforge.ev_charging.env import BLOCK, GROUPS, METHODS, TEST, batch, evaluate
from simforge.ev_charging.experiment import OUTPUT, POLICY, policies


def run_cases(path):
    params = policies(path)
    data = batch(TEST)
    results = [evaluate(data, m, params.get(m)) for m in METHODS]
    rows = []
    for j, case in enumerate(TEST):
        row = {
            "case": case,
            "group": GROUPS[case % 4],
            "n": int((data[0][:, j] > 0).sum()),
            "kwh": data[0][:, j].sum() * BLOCK,
        }
        for m, (loss, full, worst, price, _) in zip(METHODS, results, strict=True):
            row[m] = loss[0, j]
            row[m + "_full"] = full[0, j]
            row[m + "_max"] = worst[0, j]
            row[m + "_cost"] = price[0, j]
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "evaluation")
    args = parser.parse_args()
    rows = run_cases(args.policy)
    bounds = audit(rows)
    write_table(args.output_dir / "oracle.csv", bounds)
    details = {
        "visits": sum(r["n"] for r in rows),
        "requested_kwh": sum(r["kwh"] for r in rows),
        "minimum_mean_shortfall": mean(b["offline_minimum_kwh_short"] for b in bounds),
        "cases_with_unavoidable_shortfall": sum(b["offline_minimum_kwh_short"] > 0 for b in bounds),
        "possible_strict_wins": sum(
            b["best_baseline_kwh_short"] > b["offline_minimum_kwh_short"] for b in bounds
        ),
        "mean_completion": {k: mean(r[k + "_full"] for r in rows) for k in METHODS},
        "worst_single_session": {k: max(r[k + "_max"] for r in rows) for k in METHODS},
    }
    publish(args.output_dir, rows, unit="kWh/case", details=details)


if __name__ == "__main__":
    main()
