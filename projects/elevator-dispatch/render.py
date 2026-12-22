"""Draw synchronized replays from recorded simulator snapshots without a window."""

from collections import Counter, defaultdict
from collections.abc import Iterator
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1440, 884
PANEL = 684
LEFT, RIGHT = 24, 732
TOP, PITCH = 205, 64
SHAFT = (133, 263)
INSET = "#0B1422"
CARD = "#182538"
RULE = "#304259"
INK = "#F3F8FF"
DIM = "#AFBFD3"
CARS = ("#83C7FF", "#D5B0FF")
LEARNED, REFERENCE = "#7AE8C1", "#FFCC7C"
GROUPS = {
    "up": "Up peak",
    "down": "Down peak",
    "mixed": "Mixed traffic",
    "reversal": "Direction reversal",
}


@lru_cache(maxsize=24)
def _font(size):
    return ImageFont.load_default(size=size)


def _text(draw, x, y, value, size, color=INK, align="l", bold=False):
    draw.text(
        (x, y),
        str(value),
        fill=color,
        font=_font(size),
        anchor=align + "m",
        stroke_width=int(bold),
    )


def _arrow(draw, x, y, direction, color):
    draw.line((x, y + 8 * direction, x, y - 8 * direction), color, 3)
    draw.line(
        [(x - 7, y - direction), (x, y - 8 * direction), (x + 7, y - direction)],
        color,
        3,
        joint="curve",
    )


def _level(floor):
    return TOP + round((7 - floor) * PITCH)


def _building(draw, x, label, color):
    draw.rounded_rectangle((x, 84, x + PANEL, 858), radius=20, fill=CARD, outline=RULE)
    draw.rounded_rectangle((x + 21, 103, x + 27, 131), radius=3, fill=color)
    _text(draw, x + 42, 117, label, 28, color, bold=True)
    _text(draw, x + 37, 163, "FL", 17, DIM, "m")
    _text(draw, x + 349, 163, "HALL QUEUE", 17, DIM)
    _text(draw, x + PANEL - 23, 163, "PEOPLE", 17, DIM, "r")
    for i in range(8):
        y = _level(i)
        _text(draw, x + 37, y, i + 1, 23, INK, "m")
        draw.line((x + 20, y + 32, x + PANEL - 20, y + 32), RULE)
    for i, pos in enumerate(SHAFT):
        cx = x + pos
        _text(draw, cx, 163, f"CAR {'AB'[i]}", 17, CARS[i], "m")
        draw.rounded_rectangle((cx - 60, 182, cx + 60, 695), 9, INSET)
        for dx in (-50, 50):
            draw.line((cx + dx, 188, cx + dx, 687), RULE, 2)
    for dx in (298, 489):
        draw.line((x + dx, 733, x + dx, 835), RULE)
    for dx, metric in ((24, "Waiting"), (322, "Delivered"), (513, "Avg wait so far")):
        _text(draw, x + dx, 752, metric, 20, DIM)


def _background(seed, case, group, opponent):
    base = Image.new("RGB", (WIDTH, HEIGHT), INSET)
    draw = ImageDraw.Draw(base)
    draw.rounded_rectangle((25, 19, 70, 63), radius=10, fill=LEARNED)
    _arrow(draw, 39, 41, 1, INSET)
    _arrow(draw, 56, 41, -1, INSET)
    _text(draw, 86, 41, "Elevator dispatch", 34, bold=True)
    _text(draw, 450, 41, GROUPS[group], 25)
    _text(draw, 757, 41, f"Case {case}", 23, DIM)
    _text(draw, 1246, 41, "Elapsed", 21, DIM, "r")
    _building(draw, LEFT, f"DQN   /   Seed {seed}", LEARNED)
    _building(draw, RIGHT, opponent, REFERENCE)
    return base


def _cabin(draw, x, car, color):
    pos, direction, load, doors, calls = car
    y = _level(pos)
    face, text = (CARD, color) if doors else (color, INSET)
    draw.rounded_rectangle((x - 55, y - 27, x + 55, y + 27), 7, face, color, 3)
    if doors:
        for dx in (-48, 48):
            draw.line((x + dx, y - 21, x + dx, y + 21), color, 4)
    if load or calls or doors:
        _arrow(draw, x - 30, y - 5, direction, text)
    else:
        draw.line((x - 36, y - 5, x - 24, y - 5), text, 3)
    _text(draw, x + 12, y - 6, f"{load}/6", 21, text, "m")
    for slot in range(6):
        left = x - 38 + slot * 13
        draw.rectangle((left, y + 10, left + 9, y + 17), text if slot < load else None, text)


def _queue(draw, x, y, direction, count, car):
    color = CARS[car] if car is not None else DIM
    _text(draw, x + 358, y, "AB"[car] if car is not None else "?", 19, color, "m")
    _arrow(draw, x + 382, y, direction, color)
    # The number is exact even for a line longer than the hall can display.
    for i in range(min(count, 12)):
        cx = x + 409 + i * 19
        draw.ellipse((cx - 4, y - 10, cx + 4, y - 2), color)
        draw.rounded_rectangle((cx - 6, y, cx + 6, y + 9), 3, color)
    _text(draw, x + PANEL - 22, y, count, 22, color, "r")


def _history(draw, x, history, t, peak, color):
    # Shared vertical scale. The sparkline covers the last 90 simulated seconds.
    pts = [
        (x + 266 - (t - k) * 2, 819 - round(48 * history[k] / peak))
        for k in range(max(0, t - 90), t + 1)
    ]
    draw.line((x + 86, 819, x + 266, 819), RULE)
    if len(pts) > 1:
        draw.line(pts, color, 3, joint="curve")
    u, v = pts[-1]
    draw.ellipse((u - 4, v - 4, u + 4, v + 4), color)


def _state(draw, x, frame, accent):
    _, cars, delivered, waiting, wait, total, pending = frame
    inside = sum(car[2] for car in cars)
    seen = waiting + inside + delivered
    status = "All delivered" if delivered == total else f"{inside} on board"
    _text(draw, x + PANEL - 22, 117, status, 21, DIM, "r")
    queues = defaultdict(list)
    for i, car in enumerate(cars):
        _cabin(draw, x + SHAFT[i], car, CARS[i])
        for floor, direction, count in car[4]:
            queues[floor].append((direction, count, i))
    for (floor, direction), count in Counter(pending).items():
        queues[floor].append((direction, count, None))
    for floor, calls in queues.items():
        for direction, count, car in calls:
            y = _level(floor) - (15 * direction if len(calls) > 1 else 0)
            _queue(draw, x, y, direction, count, car)
    _text(draw, x + 24, 799, waiting, 36, accent, bold=True)
    _text(draw, x + 322, 799, f"{delivered}/{total}", 31)
    avg = f"{wait / seen:.2f} s" if seen else "--"
    _text(draw, x + 513, 799, avg, 32, accent, bold=True)


def frames(left, right, *, seed: int, case: int, group: str, opponent: str) -> Iterator[np.ndarray]:
    """Yield one BGR frame per simulated second. Hold a finished side until both finish."""
    if not left or not right or left[0][5] != right[0][5]:
        raise ValueError("expected two nonempty traces with equal passenger totals")
    base = _background(seed, case, group, opponent)
    duration = max(len(left), len(right))
    charts = [[s[3] for s in side] + [0] * (duration - len(side)) for side in (left, right)]
    peak = max(1, max(charts[0]), max(charts[1]))
    for t in range(duration):
        image = base.copy()
        draw = ImageDraw.Draw(image)
        _text(draw, 1412, 41, f"{t // 60:02}:{t % 60:02}", 32, INK, "r", True)
        for i, (x, side, accent) in enumerate(((LEFT, left, LEARNED), (RIGHT, right, REFERENCE))):
            _state(draw, x, side[min(t, len(side) - 1)], accent)
            _history(draw, x, charts[i], t, peak, accent)
        yield np.frombuffer(image.tobytes("raw", "BGR"), np.uint8).reshape(HEIGHT, WIDTH, 3)
