"""Paired comparisons of lower-is-better objectives on disjoint case sets."""

from math import isfinite
from statistics import mean, stdev


def compare(rows: list[dict], agents: list[str], baselines: list[str], threshold: int):
    if not (agents and baselines and len(rows) >= 2 and 0 < threshold <= len(rows)):
        raise ValueError("Expected a feasible threshold and two sets of methods")
    if len({r["case"] for r in rows}) != len(rows):
        raise ValueError("A case must not receive extra weight")
    if len(set(agents + baselines)) != len(agents) + len(baselines):
        raise ValueError("Expected distinct method IDs")
    summary = {}
    best_by_case = [min(row[b] for b in baselines) for row in rows]
    for method in baselines + agents:
        values = [row[method] for row in rows]
        if not all(isfinite(v) for v in values):
            raise ValueError(f"Invalid score for {method}")
        stats = {"mean": mean(values), "sd": stdev(values)}
        if method in agents:
            gaps = [v - b for v, b in zip(values, best_by_case, strict=True)]
            stats.update(
                wins=sum(d < 0 for d in gaps),
                ties=sum(d == 0 for d in gaps),
                losses=[r["case"] for r, g in zip(rows, gaps, strict=True) if g > 0],
            )
        summary[method] = stats
    joint = [
        r["case"] for r, b in zip(rows, best_by_case, strict=True) if max(r[a] for a in agents) < b
    ]
    ref = min(summary[b]["mean"] for b in baselines)
    means_ok = all(summary[a]["mean"] < ref for a in agents)
    return dict(
        methods=summary,
        threshold=threshold,
        joint=joint,
        means_ok=means_ok,
        passed=means_ok and len(joint) >= threshold,
    )
