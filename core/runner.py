"""Finish a visual comparison using a project's renderer and metrics."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from core.report import write_json, write_table
from core.video import write_video


@dataclass(frozen=True)
class RunResult:
    video_path: Path
    summary_path: Path
    table_path: Path
    table: list[dict]
    frames: int
    seconds: float


def replay(
    output_dir: Path, frames: Iterable[np.ndarray], fps: int, metadata: dict, table: list[dict]
) -> RunResult:
    start = perf_counter()
    video = output_dir / "comparison.mp4"
    count = write_video(video, frames, fps)
    csv_path = write_table(output_dir / "summary.csv", table)
    json_path = write_json(
        output_dir / "summary.json",
        {
            "scenario": metadata,
            "video": video.name,
            "fps": fps,
            "frames": count,
            "results": table,
        },
    )
    return RunResult(video, json_path, csv_path, table, count, perf_counter() - start)
