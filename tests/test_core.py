import csv
import json

import pytest

from core.config import RunConfig, load_config
from core.evaluate import compare
from core.new import scaffold
from core.report import write_json, write_table


def test_paired_gate_uses_strict_intersection():
    rows = [
        dict(case=1, a=1, b=2, x=3, y=4),
        dict(case=2, a=2, b=4, x=4, y=5),
        dict(case=3, a=5, b=1, x=6, y=4),
    ]
    stats = compare(rows, ["a", "b"], ["x", "y"], 2)
    assert stats["means_ok"] and not stats["passed"]
    assert stats["joint"] == [1]
    assert stats["methods"]["b"]["ties"] == 1
    assert stats["methods"]["a"]["losses"] == [3]
    with pytest.raises(ValueError):
        compare(rows + rows, ["a"], ["x"], 2)


def test_mean_is_separate_gate():
    rows = [dict(case=0, a=0, b=2), dict(case=1, a=0, b=2), dict(case=2, a=9, b=1)]
    assert not compare(rows, ["a"], ["b"], 2)["passed"]


def test_config_and_project_paths(tmp_path):
    with pytest.raises(ValueError):
        scaffold(tmp_path, "../bad")
    files = scaffold(tmp_path, "short-path", dry_run=True)
    assert not files[0].exists()
    scaffold(tmp_path, "short-path")
    with pytest.raises(FileExistsError):
        scaffold(tmp_path, "short-path")
    config = files[0].parent / "config.yaml"
    cfg = load_config(config, RunConfig, case=10)
    assert cfg.case == 10 and cfg.output_dir == tmp_path / "outputs" / "short-path"
    with pytest.raises(ValueError):
        load_config(config, RunConfig, seeed=1)
    with pytest.raises(ValueError):
        load_config(config, RunConfig, case=True)


def test_export_utf8_and_lf(tmp_path):
    rows = [{"group": "café", "value": 1}, {"group": "naïve", "value": 3}]
    a = write_json(tmp_path / "rows.json", rows)
    b = write_table(tmp_path / "rows.csv", rows)
    assert json.loads(a.read_text(encoding="utf-8")) == rows
    assert list(csv.DictReader(b.read_text(encoding="utf-8").splitlines()))[1]["group"] == "naïve"
    assert b"\r" not in b.read_bytes() + a.read_bytes()
