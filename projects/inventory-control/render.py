"""Replay the same daily orders and sales for two bakery controllers."""

import cv2
import numpy as np

from simforge.inventory_control.baselines import LABELS
from simforge.inventory_control.env import BUY, DAYS, MISS
from simforge.inventory_control.observations import MAX_ORDER

W, H = 1280, 780
AA = cv2.LINE_AA
PAPER = (228, 240, 248)
CARD = (245, 252, 255)
INK = (42, 43, 57)
GRAY = (83, 90, 109)
LINE = (193, 209, 222)
GREEN = (85, 107, 19)
COPPER = (35, 77, 165)
ALERT = (56, 41, 191)
GOLD = (86, 170, 249)
TINT = (217, 229, 241)
COLORS = (COPPER, GREEN)


def txt(img, text, x, y, sz=0.56, color=INK, weight=1, right=False):
    text = str(text)
    if right:
        x -= cv2.getTextSize(text, 0, sz, weight)[0][0]
    cv2.putText(img, text, (x, y), 0, sz, color, weight, AA)


def box(img, x, y, w, h, c):
    img[y : y + h, x : x + w] = c


def bread(img, x, y, age, radius):
    base = [(32, 84, 155), (37, 117, 199), (48, 155, 226)][age]
    cv2.ellipse(img, (x, y), (radius, 7), 0, 0, 360, base, -1, AA)
    light = tuple(min(255, c + 19) for c in base)
    cv2.ellipse(img, (x, y - 1), (radius - 1, 5), 0, 0, 360, light, -1, AA)
    for dx in (-radius // 2, 0, radius // 2):
        cv2.line(img, (x + dx - 1, y + 1), (x + dx + 1, y - 4), PAPER, 1, AA)


def shelf(img, x, y, age, n, sold, closing):
    if not 0 <= sold <= n <= MAX_ORDER:
        raise ValueError("Invalid tray count on shelf")
    txt(img, ("Last day", "2 days", "3 days")[age], x, y + 17, 0.50, GRAY)
    left = n - sold
    txt(img, f"{left} / {n}", x, y + 43, 0.58, ALERT if closing and left else INK, 2)
    # Two rows must fit even when all 55 trays arrive at once.
    columns = max(20, (n + 1) // 2)
    width = 459 // columns
    radius = width // 2 - 1
    for j in range(n):
        cx = x + 103 + (j % columns) * width + width // 2
        cy = y + 12 + (j // columns) * 21
        if j < sold:
            cv2.ellipse(img, (cx, cy), (radius, 6), 0, 0, 360, LINE, 1, AA)
        elif closing:
            cv2.line(img, (cx - 5, cy - 5), (cx + 5, cy + 5), ALERT, 2, AA)
            cv2.line(img, (cx + 5, cy - 5), (cx - 5, cy + 5), ALERT, 2, AA)
        else:
            bread(img, cx, cy, age, radius)
    for yd in (23, 44):
        box(img, x + 103, y + yd, 459, 2, LINE)


def panel(img, ix, name, rows, day, served, close, maximum):
    f = rows[day]
    x = 28 + ix * 624
    accent = COLORS[ix]
    box(img, x, 152, 600, 558, CARD)
    box(img, x, 152, 600, 5, accent)
    txt(img, name, x + 22, 197, 0.79, accent, 2)
    txt(img, "TODAY", x + 577, 196, 0.46, GRAY, 1, True)
    box(img, x + 21, 218, 558, 1, LINE)
    sold = min(f["sold"], served)
    missing = max(0, served - sold)
    bins = [f[t] for t in ("old", "recent", "order")]
    remaining = sum(bins) - sold
    for k, (label, val) in enumerate(
        zip(
            ("Ordered", "Sold", "Unserved", "Discard"),
            (f["order"], sold, missing, f["wasted"] if close else 0),
            strict=True,
        )
    ):
        xx = x + 22 + 145 * k
        txt(img, label, xx, 247, 0.54, GRAY)
        txt(img, val, xx, 286, 1.03, ALERT if val and k >= 2 else INK, 2)
    box(img, x + 21, 306, 558, 1, LINE)
    txt(img, "Shelf life", x + 22, 337, 0.56, INK, 2)
    txt(img, "Outline = sold    /    X = discarded", x + 579, 337, 0.5, GRAY, 1, True)
    for k, n in enumerate(bins):
        count = min(n, max(0, sold - sum(bins[:k])))
        shelf(img, x + 22, 352 + 56 * k, k, n, count, close and (k == 0 or day == DAYS - 1))
    txt(
        img,
        f"Carry to tomorrow   {f['carry']}" if close else f"On shelf   {remaining}",
        x + 22,
        543,
        0.57,
        accent,
        2,
    )
    cost = f["cost"] if close else BUY * f["order"] + MISS * missing
    prev = rows[day - 1]["total"] if day else 0
    txt(img, f"Day cost   {cost:.2f}", x + 578, 543, 0.56, INK, 1, True)
    box(img, x + 21, 566, 558, 1, LINE)
    txt(img, "TOTAL COST", x + 22, 598, 0.46, GRAY)
    txt(img, f"{prev + cost:,.2f}", x + 22, 645, 1.02, accent, 2)
    txt(img, "Cost per day", x + 578, 598, 0.5, GRAY, 1, True)
    completed = day + int(close)
    txt(
        img,
        f"{rows[completed - 1]['total'] / completed:.3f}" if completed else "--",
        x + 578,
        643,
        0.94,
        INK,
        2,
        True,
    )
    box(img, x + 22, 667, 556, 12, TINT)
    box(img, x + 22, 667, round(556 * (prev + cost) / maximum), 12, accent)


def frames(left, right, *, seed, baseline, case, group, fps=12):
    records = left, right
    names = f"CEM   /   Seed {seed}", LABELS[baseline]
    maximum = max(1, *(r[-1]["total"] for r in records))
    background = np.empty((H, W, 3), np.uint8)
    background[:] = PAPER
    for day in range(DAYS):
        n = records[0][day]["demand"]
        assert n == records[1][day]["demand"]
        last = day + 1 == DAYS
        steps = 24 if last else 5
        for i in range(steps + 1):
            served = round(n * i / steps)
            close = i == steps
            img = background.copy()
            txt(img, "BAKERY", 28, 48, 1.03, INK, 2)
            txt(img, "Inventory control", 206, 47, 0.78, GRAY, 1)
            txt(
                img,
                f"{group.upper()}   /   CASE {case}",
                W - 28,
                47,
                0.59,
                INK,
                2,
                True,
            )
            box(img, 28, 75, 1224, 58, INK)
            txt(img, f"DAY   {day + 1:02d} / {DAYS}", 50, 112, 0.71, CARD, 2)
            txt(
                img,
                ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")[day % 7],
                247,
                112,
                0.7,
                GOLD,
                2,
            )
            for j in range(8):
                box(img, 332 + 50 * j, 97, 45, 13, GRAY)
                box(
                    img,
                    332 + 50 * j,
                    97,
                    round(45 * min(1, max(0, (day + i / steps - 7 * j) / 7))),
                    13,
                    GOLD,
                )
            phase = "CLOSE" if close else "OPEN" if not i else "SELLING"
            txt(img, phase, 892, 112, 0.60, GOLD, 2, True)
            txt(img, f"Demand   {served} / {n} trays", 1228, 112, 0.65, CARD, 2, True)
            for ix, name in enumerate(names):
                panel(img, ix, name, records[ix], day, served, close, maximum)
            txt(
                img,
                "SIMULATION    /    One icon per tray    /    Oldest stock sells first",
                28,
                753,
                0.55,
                GRAY,
            )
            txt(
                img,
                "Final stock cleared" if last and close else "Sales shown in sequence",
                W - 28,
                753,
                0.54,
                GRAY,
                1,
                True,
            )
            yield img
            if last and close:
                for _ in range(fps * 4 - 1):
                    yield img
