"""Stream BGR simulation frames to H.264 and build lightweight GIF previews."""

import math
import subprocess
from collections.abc import Iterable
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image


def write_video(path: Path | str, frames: Iterable[np.ndarray], fps: float = 10) -> int:
    """Encode a single pass over uint8 frames, replacing the destination only on success."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    source = iter(frames)
    first = next(source, None)
    if first is None:
        raise ValueError("expected at least one frame")
    if first.ndim != 3 or first.shape[2] != 3 or first.dtype != np.uint8:
        raise ValueError("expected a uint8 BGR image")
    h, w, _ = first.shape
    if not h or not w or h % 2 or w % 2:
        raise ValueError("H.264 4:2:0 requires positive even frame dimensions")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as work, TemporaryFile() as errors:
        output = Path(work) / "render.mp4"
        # A file for stderr avoids a full output pipe blocking a long recording.
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-preset",
            "veryfast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ]
        count = 0
        try:
            with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as proc:
                assert proc.stdin is not None
                for frame in chain((first,), source):
                    if frame.shape != first.shape or frame.dtype != np.uint8:
                        raise ValueError("all frames must have the same dimensions and dtype")
                    proc.stdin.write(memoryview(np.ascontiguousarray(frame)))
                    count += 1
        except BrokenPipeError as exc:
            errors.seek(0)
            raise RuntimeError(errors.read().decode(errors="replace")) from exc
        if proc.returncode:
            errors.seek(0)
            raise RuntimeError(errors.read().decode(errors="replace"))
        output.replace(path)
    return count


def write_gif(
    path: Path | str, video: Path | str, *, width: int = 640, max_frames: int = 80
) -> None:
    """Sample the entire clip for a quick, looping README preview, including its last frame."""
    if width < 1 or max_frames < 1:
        raise ValueError("width and max_frames must be positive")
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    images: list[Image.Image] = []
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or count < 1:
            raise ValueError("cannot read video")
        selected = set(np.linspace(0, count - 1, min(count, max_frames), dtype=int))
        for i in range(count):
            if not cap.grab():
                raise ValueError(f"video ended at frame {i} of {count}")
            if i not in selected:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"cannot decode frame {i}")
            h, w = frame.shape[:2]
            size = (width, max(1, round(width * h / w)))
            small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            images.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()
    # Share a palette across all frames, including colors absent from the first one.
    strip = Image.new("RGB", (96, 54 * len(images)))
    for i, image in enumerate(images):
        strip.paste(image.resize((96, 54), Image.Resampling.NEAREST), (0, 54 * i))
    palette = strip.quantize(colors=128)
    for i, image in enumerate(images):
        images[i] = image.quantize(palette=palette, dither=Image.Dither.NONE)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        path,
        format="GIF",
        save_all=True,
        append_images=images[1:],
        loop=0,
        duration=[110] * (len(images) - 1) + [1200],
    )
