"""Load typed project settings, resolving paths relative to each YAML file."""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import TypeVar, get_type_hints

import yaml


@dataclass(frozen=True)
class RunConfig:
    case: int
    seed: int
    policy: Path
    output_dir: Path
    fps: int = 10

    def __post_init__(self):
        if not 0 <= self.case <= 9_999_999:
            raise ValueError("case must be between 0 and 9999999")
        if not 1 <= self.fps <= 60:
            raise ValueError("fps must be between 1 and 60")


Settings = TypeVar("Settings", bound=RunConfig)


def load_config(path: Path, schema: type[Settings], **overrides) -> Settings:
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("Expected a YAML mapping")
    hints = get_type_hints(schema)
    unknown = (values.keys() | overrides.keys()) - {field.name for field in fields(schema)}
    if unknown:
        raise ValueError(f"Unknown settings {sorted(unknown)}")
    for key, value in overrides.items():
        if value is not None:
            values[key] = Path(value).resolve() if hints[key] is Path else value
    for key, value in values.items():
        expected = hints[key]
        if expected is Path and isinstance(value, str) and value.strip():
            values[key] = (path.parent / value).resolve()
        elif expected is float and type(value) is int:
            values[key] = float(value)
        elif not isinstance(value, expected) or isinstance(value, bool):
            raise ValueError(f"Invalid value for {key}, expected {expected.__name__}")
    return schema(**values)
