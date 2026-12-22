"""Run a fixed six-hour schedule for either a saved policy or a charging rule."""

from pathlib import Path

import numpy as np

from core.bundle import load_bundle
from simforge.ev_charging.env import BLOCK, SEEDS, batch, evaluate

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parents[1]
OUTPUT = ROOT / "outputs" / PROJECT.name
POLICY = ROOT / "assets" / PROJECT.name / "policy.zip"


def policies(path):
    data = load_bundle(path)
    for seed in SEEDS:
        w = np.asarray(data.get(f"s{seed}"), dtype=float)
        if w.shape != (11,) or not np.isfinite(w).all():
            raise ValueError(f"Expected eleven finite coefficients for seed {seed}")
    return data


def episode(case, group, method, params):
    data = batch([case], group)
    loss, full, worst, cost, frames = evaluate(data, method, params.get(method), trace=True)
    count = done = started = 0
    requests = [0] * 4
    ids = [0] * 4
    for f in frames:
        for i, add in enumerate(f["arrivals"]):
            if add:
                started += 1
                ids[i] = started
                requests[i] = add
            if f["slots"][i] == 1:
                count += 1
                done += int(f["remaining"][i] == 0)
        f.update(ids=ids.copy(), requests=requests.copy(), departed=count, met=done)
    if started != count or abs(done / count - full.item()) > 1e-8:
        raise RuntimeError("Session counts failed to reconcile")
    return {
        "method": method,
        "n": count,
        "requested": float(data[0].sum() * BLOCK),
        "shortfall": loss.item(),
        "met": done,
        "full_pct": 100 * done / count,
        "worst": worst.item(),
        "cost": cost.item(),
    }, frames
