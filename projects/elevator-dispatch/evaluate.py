"""Reproduce the locked 48-schedule scorecard, with an optional failure replay."""

import argparse
from pathlib import Path
from statistics import mean, stdev

from core.evaluate import compare
from core.report import write_json, write_table
from simforge.elevator_dispatch.baselines import PARAMS
from simforge.elevator_dispatch.env import GROUPS, SEEDS
from simforge.elevator_dispatch.experiment import HOLD, OUTPUT, POLICY, episode, network

RULES = list(PARAMS)
AGENTS = [f"s{s}" for s in SEEDS]
METHODS = RULES + AGENTS


def run_cases(path, cases):
    models = {f"s{s}": network(path, s) for s in SEEDS}
    rows = []
    for k in cases:
        row = dict(case=k, group=GROUPS[k % 4])
        for method in METHODS:
            result, _ = episode(k, method, model=models.get(method))
            row[method] = result["wait"]
            if row.setdefault("n", result["n"]) != result["n"]:
                raise RuntimeError(f"Different passenger totals in case {k}")
            for metric in ("p95", "peak", "journey"):
                row[f"{method}_{metric}"] = result[metric]
        # Diagnostic only. Disable the entire trainable part without changing its inputs.
        row["prior"] = episode(k, "prior", model=lambda x: int(x[:, 0].argmax()))[0]["wait"]
        row["joint"] = max(row[a] for a in AGENTS) < min(row[b] for b in RULES)
        rows.append(row)
    return rows


def summarize(rows):
    report = compare(rows, AGENTS, RULES, 20)
    report["n"] = sum(r["n"] for r in rows)
    report["seed_sd"] = stdev(report["methods"][a]["mean"] for a in AGENTS)
    report["prior_mean"] = mean(r["prior"] for r in rows)
    for method, stats in report["methods"].items():
        stats.update(
            mean_p95=mean(r[f"{method}_p95"] for r in rows),
            peak=max(r[f"{method}_peak"] for r in rows),
            mean_journey=mean(r[f"{method}_journey"] for r in rows),
        )
    report["groups"] = {}
    for group in GROUPS:
        subset = [r for r in rows if r["group"] == group]
        report["groups"][group] = {k: mean(r[k] for r in subset) for k in METHODS}
        report["groups"][group]["joint"] = sum(r["joint"] for r in subset)
    gap, case, agent, rule = max(
        (r[a] - r[b], r["case"], a, b) for r in rows for a in AGENTS for b in RULES
    )
    report["worst"] = dict(case=case, agent=agent, rule=rule, gap=gap)
    return report


def markdown(report):
    lines = [
        "| Controller | Wait ± SD (s) | Mean p95 (s) | Max (s) | Journey (s) | W / T / L |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, m in report["methods"].items():
        outcomes = f"{m['wins']} / {m['ties']} / {len(m['losses'])}" if key in AGENTS else "—"
        lines.append(
            f"| {key} | {m['mean']:.3f} ± {m['sd']:.3f} | {m['mean_p95']:.3f} "
            f"| {m['peak']} | {m['mean_journey']:.3f} | {outcomes} |"
        )
    lines.extend(
        [
            "",
            "| Traffic | b1 | b2 | s11 | s22 | s33 | Joint |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, row in report["groups"].items():
        values = " | ".join(f"{row[m]:.3f}" for m in METHODS)
        lines.append(f"| {name} | {values} | {row['joint']}/12 |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "evaluation")
    parser.add_argument("--replay-worst", action="store_true")
    args = parser.parse_args()
    rows = run_cases(args.policy, HOLD)
    report = summarize(rows)
    out = args.output_dir
    write_table(out / "cases.csv", rows)
    write_json(out / "evaluation.json", report)
    table = markdown(report)
    (out / "results.md").write_text(table, encoding="utf-8", newline="\n")
    print(table)
    print(f"Joint {len(report['joint'])}/{len(rows)} | passed={report['passed']}")
    print(f"Prior alone {report['prior_mean']:.4f} s | worst gap {report['worst']}")
    if args.replay_worst:
        from simforge.elevator_dispatch.run import simulate

        worst = report["worst"]
        case = worst["case"]
        simulate(
            case=case,
            group=GROUPS[case % 4],
            intensity=1.0,
            seed=int(worst["agent"][1:]),
            baseline=worst["rule"],
            policy=args.policy,
            output_dir=out / "worst",
        )


if __name__ == "__main__":
    main()
