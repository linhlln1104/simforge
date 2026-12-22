"""The saved models, scoring protocol and published tables must stay in sync."""

from pathlib import Path

from simforge.elevator_dispatch.evaluate import markdown, run_cases, summarize
from simforge.elevator_dispatch.experiment import HOLD, POLICY


def test_published_evaluation():
    assert list(HOLD) == list(range(91000, 91048))
    rows = run_cases(POLICY, HOLD)
    report = summarize(rows)
    project = Path(__file__).resolve().parents[1] / "projects" / "elevator-dispatch"
    assert markdown(report).strip() in (project / "README.md").read_text(encoding="utf-8")
    assert report["n"] == 4792
    assert report["joint"] == [r["case"] for r in rows if r["joint"]]
    assert len(report["joint"]) == 16 and not report["passed"]
    assert report["means_ok"] and report["threshold"] == 20
    assert report["worst"]["case"] == 91016
    assert f"{report['prior_mean']:.3f}" == "14.396"
