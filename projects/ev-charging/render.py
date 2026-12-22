"""Side-by-side snapshots of the four bays after each charging decision."""

import cv2 as cv
import numpy as np

from simforge.ev_charging.env import BLOCK, STEPS

W, H = 1280, 760
COPIES = 5
BG = (32, 23, 16)
BASE = (47, 35, 25)
ROW = (62, 47, 35)
FG = (250, 243, 235)
SOFT = (200, 179, 158)
TEAL = (191, 227, 79)
BLUE = (250, 192, 117)
AMBER = (95, 177, 255)
TRACK = (93, 75, 57)
GREEN = (181, 230, 124)


def txt(im, x, y, s, k=0.52, color=FG, bold=1, right=False):
    s = str(s)
    if right:
        x -= cv.getTextSize(s, cv.FONT_HERSHEY_SIMPLEX, k, bold)[0][0]
    cv.putText(im, s, (int(x), int(y)), cv.FONT_HERSHEY_SIMPLEX, k, color, bold, cv.LINE_AA)


def box(im, x, y, w, h, c):
    im[y : y + h, x : x + w] = c


def car(im, x, y, c):
    for dx in (-22, 19):
        for dy in (-14, 6):
            box(im, x + dx, y + dy, 4, 9, BG)
    for dx in (-13, 13):
        cv.circle(im, (x + dx, y), 14, c, -1, cv.LINE_AA)
    box(im, x - 13, y - 14, 26, 29, c)
    cv.fillConvexPoly(
        im,
        np.array([[-17, -9], [13, -11], [18, -7], [18, 7], [13, 11], [-17, 9]]) + [x, y],
        BG,
        cv.LINE_AA,
    )
    box(im, x - 11, y - 9, 19, 19, c)
    for dy in (-8, 5):
        box(im, x + 22, y + dy, 3, 4, FG)
        box(im, x - 24, y + dy, 3, 4, AMBER)


def panel(im, x, frames, t, title, color, ceiling):
    f = frames[t]
    box(im, x, 104, 610, 598, BASE)
    box(im, x, 104, 610, 4, color)
    txt(im, x + 18, 148, title, 0.76, color, 2)
    txt(
        im,
        x + 588,
        147,
        f"{sum(f['allocation']) * 3} / {f['limit'] * 3} kW",
        0.64,
        FG,
        2,
        True,
    )
    for dx, label in [
        (18, "BAY"),
        (86, "EV"),
        (189, "REQUEST FILLED"),
        (394, "POWER"),
        (508, "LEAVES"),
    ]:
        txt(im, x + dx, 193, label, 0.45, SOFT)
    for i in range(4):
        y = 209 + 79 * i
        box(im, x + 12, y, 586, 72, ROW)
        txt(im, x + 24, y + 43, chr(65 + i), 0.68, FG, 2)
        n = f["slots"][i]
        if n == 0:
            txt(im, x + 83, y + 42, "Available", 0.58, SOFT)
            continue
        c = (TEAL, BLUE, (153, 144, 253), (248, 170, 201))[i]
        car(im, x + 90, y + 36, c)
        txt(im, x + 122, y + 42, f"#{f['ids'][i]:02d}", 0.49, FG)
        req = f["requests"][i]
        rem = f["remaining"][i]
        block = f["allocation"][i]
        fg = GREEN if rem == 0 else AMBER if n == 1 else color
        box(im, x + 189, y + 19, 166, 10, TRACK)
        box(im, x + 189, y + 19, round(166 * (req - rem) / req), 10, fg)
        txt(im, x + 189, y + 53, f"{(req - rem) * BLOCK:.2f} / {req * BLOCK:.2f} kWh", 0.45, FG)
        txt(
            im,
            x + 449,
            y + 33,
            f"{block * 3} kW",
            0.56,
            color if block else SOFT,
            2 if block else 1,
            True,
        )
        for j in range(f["max"][i]):
            box(im, x + 388 + j * 16, y + 44, 12, 7, color if j < block else TRACK)
        if n == 1:
            txt(im, x + 580, y + 29, "LEAVING", 0.45, fg, 1, True)
            txt(
                im,
                x + 580,
                y + 55,
                "Filled" if not rem else f"-{rem * BLOCK:.2f} kWh",
                0.53,
                fg,
                2,
                True,
            )
        else:
            txt(im, x + 580, y + 44, f"{(n - 1) * 5} min", 0.60, FG, 1, True)
    txt(im, x + 20, 559, "REQUESTS MET", 0.48, SOFT)
    txt(im, x + 20, 607, f"{f['met']} / {f['departed']}", 1.1, color, 2)
    txt(im, x + 588, 559, "CUMULATIVE SHORTFALL", 0.48, SOFT, 1, True)
    txt(im, x + 588, 607, f"{f['short_kwh']:.2f} kWh", 1.0, AMBER, 2, True)
    box(im, x + 20, 627, 568, 52, BG)
    for i in range(t + 1):
        v = frames[i]["short_kwh"]
        h = round(v * 46 / ceiling)
        xx = x + 20 + int(568 * i / STEPS)
        box(im, xx, 676 - h, 6, h, AMBER)


def scene(r, panels, t, ceiling):
    im = np.full((H, W, 3), BG, dtype=np.uint8)
    txt(im, 24, 47, "EV charging", 1.05, FG, 2)
    txt(
        im,
        265,
        46,
        f"Case {r['case']}   /   {r['group']}   /   {r['n']} sessions",
        0.57,
        SOFT,
    )
    m = (t + 1) * 5
    txt(im, 1256, 47, f"{m // 60:02d}:{m % 60:02d}   /   06:00", 0.85, FG, 2, True)
    box(im, 22, 74, 1236, 5, TRACK)
    box(im, 22, 74, round(1236 * m / (5 * STEPS)), 5, TEAL)
    for j, (title, data) in enumerate(panels):
        panel(im, 22 + 626 * j, data, t, title, (TEAL, BLUE)[j], ceiling)
    txt(
        im,
        24,
        739,
        "5 min per step   /   Power during the step   /   Remaining time at step end",
        0.51,
        SOFT,
    )
    txt(im, 1255, 739, "Shortfall counted on departure", 0.51, AMBER, 1, True)
    return im


def frames(left, right, *, case, group, seed, opponent):
    """One step takes five frames, or half a second at the default 10 fps."""
    if len(left) != STEPS or len(right) != STEPS:
        raise ValueError("Incomplete charging trace")
    for a, b in zip(left, right, strict=True):
        if any(a[k] != b[k] for k in ("tick", "arrivals", "slots", "max", "limit")):
            raise ValueError("Charging scenarios differ")
    labels = dict(case=case, group=group, n=left[-1]["departed"])
    panels = [(f"CEM   /   Seed {seed}", left), (opponent, right)]
    ceiling = max(BLOCK, left[-1]["short_kwh"], right[-1]["short_kwh"])
    for tick in range(STEPS):
        image = scene(labels, panels, tick, ceiling)
        for _ in range(COPIES):
            yield image
