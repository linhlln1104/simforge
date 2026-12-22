"""Synchronize two locally sensed maps on a common energy clock."""

from bisect import bisect_right
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from simforge.robot_coverage.baselines import LABELS
from simforge.robot_coverage.env import BUDGET, HOME, H, W

WIDTH, HEIGHT = 1440, 860
PANEL, TILE, TOP = 684, 45, 175
BG, CARD = "#0B1422", "#172639"
RULE, UNSEEN, FLOOR = "#324762", "#21344A", "#536B83"
INK, MUTED = "#F3F8FF", "#B4C8DD"
TEAL, GOLD = "#64E2BF", "#FEC778"
GROUPS = {
    "furniture": "Furniture clusters",
    "partitions": "Partitions",
    "clutter": "Clutter",
    "rooms": "Connected rooms",
}


@lru_cache(maxsize=12)
def _font(size):
    return ImageFont.load_default(size=size)


def _text(draw, xy, text, size, color=INK, align="l", bold=False):
    draw.text(
        xy, str(text), fill=color, font=_font(size), anchor=align + "m", stroke_width=int(bold)
    )


def _robot(draw, cx, cy):
    draw.ellipse((cx - 20, cy - 20, cx + 20, cy + 20), BG)
    draw.ellipse((cx - 17, cy - 17, cx + 17, cy + 17), INK)
    draw.arc((cx - 13, cy - 13, cx + 13, cy + 13), 190, 350, BG, width=3)
    draw.ellipse((cx - 7, cy - 4, cx + 7, cy + 10), CARD)
    draw.ellipse((cx - 3, cy, cx + 3, cy + 6), TEAL)


def _center(x, cell):
    return x + 27 + TILE * (cell % W) + TILE // 2, TOP + TILE * (cell // W) + TILE // 2


def _background(case, group, seed, baseline):
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    _robot(draw, 48, 43)
    _text(draw, (88, 43), "Robot coverage", 34, bold=True)
    _text(draw, (442, 43), GROUPS[group], 26)
    _text(draw, (760, 43), f"Map {case}", 23, MUTED)
    _text(draw, (1216, 43), "Energy tick", 21, MUTED, "r")
    for x, title, accent in ((24, f"CEM   /   Seed {seed}", TEAL), (732, LABELS[baseline], GOLD)):
        draw.rounded_rectangle((x, 87, x + PANEL, 774), 20, CARD, RULE)
        draw.rounded_rectangle((x + 26, 112, x + 32, 144), 3, accent)
        _text(draw, (x + 47, 128), title, 29, accent, bold=True)
        for dx, caption in ((28, "Cells cleaned"), (258, "Missed"), (470, "Battery left")):
            _text(draw, (x + dx, 666), caption, 22, MUTED)
        draw.line((x + 232, 649, x + 232, 716), RULE)
        draw.line((x + 442, 649, x + 442, 716), RULE)
        draw.rounded_rectangle((x + 27, 739, x + PANEL - 27, 748), 4, RULE)
    for x, col, label in (
        (32, UNSEEN, "Unknown"),
        (216, FLOOR, "Visible floor"),
        (421, BG, "Wall"),
        (553, TEAL, "Cleaned"),
        (742, BG, "Dock"),
    ):
        draw.rounded_rectangle((x, 806, x + 26, 832), 5, col, RULE)
        if label == "Wall":
            _text(draw, (x + 13, 819), "X", 16, MUTED, "m")
        if label == "Dock":
            _text(draw, (x + 13, 819), "H", 17, GOLD, "m")
        if label == "Cleaned":
            draw.rectangle((x + 13, 806, x + 26, 832), GOLD)
        _text(draw, (x + 40, 819), label, 22, MUTED)
    _text(draw, (1412, 819), "1 per move   /   +1 per turn", 22, MUTED, "r")
    return image


def _panel(draw, x, result, times, floor, t, accent):
    end = bisect_right(times, t)
    path = result.trace[:end]
    pos, spent, known, returning = path[-1]
    clean = {step[0] for step in path}
    phase = "Docked" if spent == result.energy else "Returning" if returning else "Exploring"
    _text(draw, (x + PANEL - 28, 128), phase, 24, accent if returning else MUTED, "r")
    for q in range(W * H):
        cx, cy = _center(x, q)
        if q in clean:
            color = accent
        elif q not in known:
            color = UNSEEN
        elif q in floor:
            color = FLOOR
        else:
            color = BG
        draw.rounded_rectangle((cx - 20, cy - 20, cx + 20, cy + 20), 5, color)
        if q in known and q not in floor:
            draw.line((cx - 8, cy - 8, cx + 8, cy + 8), MUTED, 3)
            draw.line((cx - 8, cy + 8, cx + 8, cy - 8), MUTED, 3)

    trail = [_center(x, step[0]) for step in path[-13:]]
    if len(trail) > 1:
        draw.line(trail, BG, width=4, joint="curve")
    hx, hy = _center(x, HOME)
    draw.rounded_rectangle((hx - 18, hy - 18, hx + 18, hy + 18), 6, BG)
    _text(draw, (hx, hy), "H", 22, GOLD, "m", True)
    _robot(draw, *_center(x, pos))
    left = BUDGET - spent
    _text(draw, (x + 28, 704), f"{len(clean)} / {result.size}", 31, bold=True)
    _text(
        draw,
        (x + 258, 704),
        f"{100 * (result.size - len(clean)) / result.size:.1f}%",
        31,
        accent,
        bold=True,
    )
    _text(draw, (x + 470, 704), f"{left} / {BUDGET}", 31)
    if left:
        length = round((PANEL - 54) * left / BUDGET)
        draw.rounded_rectangle((x + 27, 739, x + 27 + length, 748), min(4, length // 2), accent)


def frames(left, right, *, floor, seed, case, group, baseline):
    """One tick per unit. A turn costing two appears only once both units are paid."""
    background = _background(case, group, seed, baseline)
    sides = [(24, left, TEAL), (732, right, GOLD)]
    times = [[step[1] for step in result.trace] for _, result, _ in sides]
    for clock in range(-5, BUDGET + 16):
        t = max(0, min(clock, BUDGET))
        image = background.copy()
        draw = ImageDraw.Draw(image)
        _text(draw, (1412, 43), f"{t} / {BUDGET}", 30, INK, "r", True)
        for (x, result, accent), ticks in zip(sides, times, strict=True):
            _panel(draw, x, result, ticks, floor, t, accent)
        yield np.asarray(image)[:, :, ::-1]
