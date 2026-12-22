"""Render recorded FIFO queues. Charts share scales but are never passed to a controller."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from simforge.queue_autoscaling.env import MAX_WORKERS, PERIOD

WIDTH, HEIGHT = 1440, 884
BG, CARD, GRID = "#0B1422", "#182538", "#304259"
INK, DIM = "#F3F8FF", "#AFBFD3"
MINT, AMBER, BLUE, RED = "#7AE8C1", "#FFCC7C", "#83C7FF", "#FF918A"
LABELS = {
    "steady": "Steady traffic",
    "peak": "Single peak",
    "flash": "Flash crowd",
    "double": "Double peak",
}


@lru_cache(maxsize=16)
def _font(size):
    return ImageFont.load_default(size=size)


def _text(draw, x, y, value, size=21, color=INK, right=False, bold=False):
    draw.text(
        (x, y),
        str(value),
        font=_font(size),
        fill=color,
        anchor="rm" if right else "lm",
        stroke_width=int(bold),
    )


def _plot(draw, x, y, width, height, values, steps, limit, color):
    draw.rounded_rectangle((x, y, x + width, y + height), 8, BG)
    for k in range(1, 4):
        line = y + k * height // 4
        draw.line((x + 6, line, x + width - 6, line), GRID)
    points = [
        (
            x + 6 + round(i * (width - 12) / (steps - 1)),
            y + height - 6 - round(v * (height - 12) / limit),
        )
        for i, v in enumerate(values)
    ]
    if len(points) > 1:
        draw.line(points, color, 4, joint="curve")
    a, b = points[-1]
    draw.ellipse((a - 5, b - 5, a + 5, b + 5), color)


def _panel(draw, x, name, color, trace, summary, i, steps, queue_max, age_max):
    frame = trace[min(i, len(trace) - 1)]
    start, end = x + 24, x + 660
    finished = i >= len(trace) - 1
    draw.rounded_rectangle((x, 258, x + 684, 826), 18, fill=CARD, outline=GRID)
    draw.rounded_rectangle((start, 280, start + 6, 307), 3, fill=color)
    _text(draw, start + 20, 293, name, 27, color, bold=True)
    _text(
        draw, end, 293, "All served" if finished else f"{frame['seen']:,} received", 21, DIM, True
    )
    # Slot colors represent the full paid period, including the final interval.
    for j in range(MAX_WORKERS):
        tint = (
            MINT
            if j < frame["active"]
            else (AMBER if j < frame["active"] + frame["boot"] else GRID)
        )
        sx = start + 20 * j
        draw.rounded_rectangle((sx, 328, sx + 15, 355), 3, tint)
    _text(draw, start, 380, f"{frame['active']} active", 20, MINT)
    _text(draw, start + 185, 380, f"{frame['boot']} starting", 20, AMBER)
    _text(draw, end, 380, f"{MAX_WORKERS} slots", 20, DIM, True)
    for dx, header, value in (
        (0, "In queue", frame["queued"]),
        (180, "Served", frame["done"]),
        (393, "Worker-seconds", frame["cost"]),
    ):
        _text(draw, start + dx, 422, header, 20, DIM)
        _text(draw, start + dx, 458, f"{value:,}", 34, INK, bold=True)
    history = trace[: i + 1]
    queue = [item["queued"] for item in history]
    _text(draw, start, 505, "Queue length", 20, DIM)
    _text(draw, end, 505, f"Peak   {max(queue):,}", 20, color, True)
    _plot(draw, start, 526, 636, 78, queue, steps, queue_max, color)
    _text(draw, start, 632, "Oldest waiting request", 20, DIM)
    _text(draw, end, 632, f"{frame['oldest']} s", 20, AMBER, True)
    _plot(draw, start, 652, 636, 78, [item["oldest"] for item in history], steps, age_max, AMBER)
    _text(draw, start, 778, f"Served over 90 s     {frame['late']:,}", 20, DIM)
    if finished:
        status = "Miss" if summary["violation"] else "Pass"
        _text(
            draw,
            end,
            778,
            f"{status}    /    p95   {summary['p95']} s",
            23,
            RED if summary["violation"] else MINT,
            True,
            True,
        )
    else:
        _text(draw, end, 778, f"Target    {frame['desired']} workers", 20, INK, True)


def frames(left, right, rows, *, case, group, seed, opponent, fps):
    """Each step covers 15 simulated seconds. Hold both final readouts for two seconds."""
    if not left or not right or rows[0]["n"] != rows[1]["n"]:
        raise ValueError("A paired replay needs matching nonempty traffic schedules")
    steps = max(len(left), len(right))
    queue_max = max(1, max(f["queued"] for f in left + right))
    age_max = max(1, max(f["oldest"] for f in left + right))
    top = max(1, max(f["arrivals"] for f in left))
    arrivals = [f["arrivals"] for f in left] + [0] * (steps - len(left))
    for i in range(steps):
        assert left[min(i, len(left) - 1)]["seen"] == right[min(i, len(right) - 1)]["seen"]
        image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((25, 19, 70, 63), 10, fill=BLUE)
        for j, h in enumerate([10, 18, 26]):
            draw.rectangle((35 + j * 10, 54 - h, 40 + j * 10, 54), BG)
        _text(draw, 86, 41, "Queue autoscaling", 34, bold=True)
        _text(draw, 460, 41, LABELS[group], 25)
        _text(draw, 757, 41, f"Case {case}", 23, DIM)
        _text(draw, 1246, 41, "Elapsed", 21, DIM, True)
        t = (i + 1) * PERIOD
        _text(draw, 1412, 41, f"{t // 60:02}:{t % 60:02}", 32, INK, True, True)
        draw.rounded_rectangle((24, 82, 1416, 238), 18, fill=CARD, outline=GRID)
        _text(draw, 48, 115, "Shared input", 21, DIM)
        _text(draw, 48, 159, arrivals[i], 34, BLUE, bold=True)
        _text(draw, 48, 201, f"requests / {PERIOD} s", 20, DIM)
        _plot(draw, 287, 104, 1105, 112, arrivals[: i + 1], steps, top, BLUE)
        _panel(
            draw, 24, f"CEM   /   Seed {seed}", MINT, left, rows[0], i, steps, queue_max, age_max
        )
        _panel(draw, 732, opponent, AMBER, right, rows[1], i, steps, queue_max, age_max)
        _text(
            draw, 28, 854, "FIFO     /     p95 at most 60 s     /     At most 1% over 90 s", 20, DIM
        )
        _text(draw, 1412, 854, "30 s paid startup   /   3 s service", 20, DIM, True)
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        yield bgr
    for _ in range(2 * fps):
        yield bgr
