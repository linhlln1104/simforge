"""The four compact demos must coexist with the original elevator project."""

import json
from importlib import import_module
from pathlib import Path
from zipfile import ZipFile

import pytest

from core.benchmark import summarize
from core.bundle import load_bundle, save_bundle
from core.demo import comparison

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ["inventory-control", "queue-autoscaling", "robot-coverage", "ev-charging"]


def test_bundle_contains_only_json(tmp_path):
    target = tmp_path / "weights.zip"
    model = {"s11": [-1.25, 0.2]}
    save_bundle(target, model)
    before = target.read_bytes()
    save_bundle(target, model)
    assert before == target.read_bytes()
    assert load_bundle(target) == model
    with ZipFile(target) as z:
        assert z.namelist() == ["policy.json"]
        assert json.loads(z.read("policy.json")) == model
    with pytest.raises(ValueError):
        save_bundle(target, {"s11": [float("nan")]})
    with ZipFile(target, "a") as z:
        z.writestr("additional", "extra data")
    with pytest.raises(ValueError):
        load_bundle(target)


def test_service_failure_overrides_a_lower_score():
    rows = [dict(case=i, group="g", s11=1, s22=2, s33=3, b1=4, b2=5) for i in range(20)]
    assert summarize(rows, unit="s")["passed"]
    blocked = summarize(rows, unit="s", service_ok=False)
    assert not blocked["passed"] and len(blocked["joint"]) == 20


@pytest.mark.parametrize("name", PROJECTS)
def test_project_entrypoints(name, tmp_path, monkeypatch):
    package = "simforge." + name.replace("-", "_")
    entry = import_module(package + ".app")
    runner = import_module(package + ".run")
    demo = runner.DEMO
    assert entry.TITLE == demo.title
    assert demo.project == ROOT / "projects" / name
    cfg = demo.settings()
    assert cfg.policy.parent == ROOT / "assets" / name and cfg.policy.is_file()
    assert cfg.output_dir == ROOT / "outputs" / name
    for asset in ("demo.gif", "thumb.gif"):
        assert (cfg.policy.parent / asset).is_file()
    with pytest.raises(ValueError):
        demo.settings(seed=12)
    with pytest.raises(ValueError):
        demo.settings(group="unknown")

    # Exercise an alternate scenario through the UI's exact callback without encoding a movie.
    def probe(path, frames, fps, scenario, table):
        assert path == tmp_path
        assert scenario["seed"] == 33 and scenario["baseline"] == "b1"
        assert [row["method"] for row in table] == ["s33", "b1"]
        assert next(iter(frames)).shape[-1] == 3
        return table

    monkeypatch.setattr(runner, "replay", probe)
    group = next(key for key in demo.groups if key != cfg.group)
    params = demo.settings(case=21, group=group, seed=33, baseline="b1", output_dir=tmp_path)
    table = demo.simulate(**vars(params))
    assert demo.baselines["b1"] in comparison(demo, params, table)


def test_catalog_tabs_build_together(monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
    import app

    expected = {"elevator-dispatch", *PROJECTS}
    assert expected.issubset(app.catalog())
    config = app.build_app().get_config_file()
    endpoints = {d["api_name"] for d in config["dependencies"]}
    assert {k.replace("-", "_") for k in expected}.issubset(endpoints)
    assert not config["analytics_enabled"]
