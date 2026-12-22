"""Exercise both UI entry points without running a server or training a policy."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "projects" / "elevator-dispatch" / "app.py"


@pytest.fixture
def gr(monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
    monkeypatch.setenv("GRADIO_RUN_HISTORY", "False")
    import gradio

    return gradio


def test_local_launcher(gr, monkeypatch):
    launch = Mock()
    monkeypatch.setattr(gr.Blocks, "launch", launch)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["app.py", "--project", "elevator-dispatch", "--port", "7921"])
    runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
    options = launch.call_args.kwargs
    assert options["server_name"] == "127.0.0.1"
    assert options["server_port"] == 7921
    assert options["share"] is False
    assert options["enable_monitoring"] is False
    assert not options["theme"]._stylesheets


def test_paired_run(gr, monkeypatch, tmp_path):
    simulate = Mock(
        return_value=SimpleNamespace(
            video_path=tmp_path / "demo.mp4",
            table_path=tmp_path / "table.csv",
            summary_path=tmp_path / "summary.json",
            table=[
                dict(n=58, wait=22.75, p95=46, peak=81, journey=39.2),
                dict(n=58, wait=20.5, p95=39, peak=75, journey=37.25),
            ],
        )
    )
    monkeypatch.setattr("simforge.elevator_dispatch.run.simulate", simulate)
    app = runpy.run_path(str(PROJECT))
    config = app["build_app"]().get_config_file()
    assert config["analytics_enabled"] is False
    assert any(d["api_name"] == "simulate" for d in config["dependencies"])
    run_case = app["run_case"]
    with pytest.raises(gr.Error):
        run_case(None, "mixed", 1, 11, "b2")
    simulate.assert_not_called()
    params = dict(case=43, group="down", intensity=1.15, seed=33, baseline="b1")
    video, stats, csv, summary, preview, results = run_case(**params)
    first = simulate.call_args.kwargs["output_dir"]
    simulate.assert_called_once_with(**params, output_dir=first)
    assert first.parent == app["OUTPUT"]
    assert Path(video).suffix == ".mp4"
    assert Path(csv).suffix == ".csv" and Path(summary).suffix == ".json"
    assert "increases" in stats and "2.25 s" in stats and "58 passengers" in stats
    assert "Down peak" in stats and "DQN · 33" in stats
    assert not preview["visible"] and results["visible"]
    run_case(**params)
    assert simulate.call_args.kwargs["output_dir"] != first
