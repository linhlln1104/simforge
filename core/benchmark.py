"""Publish comparable scorecards for simulations with two rules and three training seeds."""

from pathlib import Path
from statistics import mean, stdev

import numpy as np

from core.evaluate import compare
from core.report import write_json, write_table

RULES = ["b1", "b2"]
AGENTS = ["s11", "s22", "s33"]
METHODS = RULES + AGENTS


def native(value):
    if isinstance(value, dict):
        return {k: native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def summarize(rows, *, unit, details=None, service_ok=True):
    result = compare(rows, AGENTS, RULES, 20)
    result.update(
        unit=unit,
        cases=len(rows),
        service_ok=bool(service_ok),
        passed=result["passed"] and bool(service_ok),
        seed_sd=stdev(result["methods"][k]["mean"] for k in AGENTS),
        groups={},
        details=native(details or {}),
    )
    for group in dict.fromkeys(r["group"] for r in rows):
        batch = [r for r in rows if r["group"] == group]
        means = {k: mean(r[k] for r in batch) for k in METHODS}
        result["groups"][group] = dict(
            **means, cases=len(batch), joint=sum(r["case"] in result["joint"] for r in batch)
        )
    return result


def markdown(result):
    lines = [
        f"| Controller | Mean ± SD ({result['unit']}) | Wins | Ties | Losses |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, m in result["methods"].items():
        wtl = f"{m['wins']} | {m['ties']} | {len(m['losses'])}" if key in AGENTS else "— | — | —"
        lines.append(f"| {key} | {m['mean']:.4f} ± {m['sd']:.4f} | {wtl} |")
    lines.extend(
        [
            "",
            "| Scenario | b1 | b2 | s11 | s22 | s33 | Joint wins |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for group, m in result["groups"].items():
        numbers = " | ".join(f"{m[key]:.4f}" for key in METHODS)
        lines.append(f"| {group} | {numbers} | {m['joint']}/{m['cases']} |")
    status = "Passed" if result["passed"] else "Not passed"
    joint = f"{len(result['joint'])}/{result['cases']}"
    lines.extend(["", f"**{status}.** All three seeds beat both baselines in {joint} cases."])
    return "\n".join(lines) + "\n"


def publish(
    output_dir: Path,
    rows: list[dict],
    *,
    unit: str,
    details: dict | None = None,
    service_ok: bool = True,
) -> str:
    rows = native(rows)
    result = summarize(rows, unit=unit, details=details, service_ok=service_ok)
    table = markdown(result)
    output_dir = Path(output_dir)
    write_table(output_dir / "cases.csv", rows)
    write_json(output_dir / "evaluation.json", result)
    (output_dir / "results.md").write_text(table, encoding="utf-8", newline="\n")
    print(table)
    return table
