"""Local sensing, shortest reachable frontiers and a guaranteed route to the dock."""

import random
from dataclasses import dataclass
from statistics import mean

W, H = 14, 10
HOME = W * (H - 1)
BUDGET = 124
GROUPS = ("furniture", "partitions", "clutter", "rooms")
SEEDS = (11, 22, 33)
HELD = tuple(range(90000, 90048))
DIR = (1, -W, -1, W)
NB = tuple(
    tuple(i + d for d in DIR if 0 <= i + d < W * H and abs(i % W - (i + d) % W) <= 1)
    for i in range(W * H)
)


def reachable(floor):
    todo = [HOME]
    cells = {HOME}
    for p in todo:
        for q in NB[p]:
            if q in floor and q not in cells:
                cells.add(q)
                todo.append(q)
    return cells


def floorplan(seed, group=None):
    rng = random.Random(int(seed))
    kind = seed % len(GROUPS) if group is None else GROUPS.index(group)
    while True:
        floor = set(range(W * H))
        if kind == 0:
            for _ in range(5):
                x, y = rng.randrange(1, W - 2), rng.randrange(1, H - 2)
                floor.difference_update(
                    [x + y * W, x + 1 + y * W, x + (y + 1) * W, x + 1 + (y + 1) * W]
                )
        if kind == 1:
            for x in (rng.randrange(3, 6), rng.randrange(8, 11)):
                gaps = {rng.randrange(1, 5), rng.randrange(5, 10)}
                floor.difference_update(x + y * W for y in range(H) if y not in gaps)
            floor.difference_update(rng.sample(sorted(floor), 7))
        if kind == 2:
            floor.difference_update(rng.sample(range(W * H), rng.randint(24, 34)))
        if kind == 3:
            x, y = rng.randrange(4, W - 4), rng.randrange(3, H - 3)
            doors = {rng.randrange(y), rng.randrange(y + 1, H)}
            floor.difference_update(x + j * W for j in range(H) if j not in doors)
            doors = {rng.randrange(x), rng.randrange(x + 1, W)}
            floor.difference_update(i + y * W for i in range(W) if i not in doors)
            floor.difference_update(rng.sample(sorted(floor), 5))
        floor.update([HOME, HOME + 1, HOME - W])
        cells = reachable(floor)
        if len(cells) >= 94:
            return frozenset(floor), len(cells)


def scan(pos, floor, observed):
    # Sense adjacent cells, then look one cell further through open neighbors only.
    for q in NB[pos]:
        observed[q] = q in floor
        if observed[q]:
            for v in NB[q]:
                observed[v] = v in floor


def shortest_frontiers(pos, clean, known):
    # Shortest paths over cleaned floor, stopping at the first unclean cells.
    routes = {pos: ()}
    last = [pos]
    while last:
        nxt = []
        goals = []
        for p in last:
            for q in NB[p]:
                if q in routes or not known.get(q, False):
                    continue
                routes[q] = routes[p] + (q,)
                if q in clean:
                    nxt.append(q)
                else:
                    goals.append(routes[q])
        if goals:
            return goals
        last = nxt
    return []


def dockroute(pos, clean):
    # Find a concrete route home over cleaned floor only.
    parent = {pos: None}
    todo = [pos]
    for p in todo:
        for q in NB[p]:
            if q not in clean or q in parent:
                continue
            parent[q] = p
            if q == HOME:
                v = q
                path = []
                while v != pos:
                    path.append(v)
                    v = parent[v]
                return tuple(reversed(path))
            todo.append(q)
    raise AssertionError("No known path home")


def travel(pos, direction, path):
    energy = 0
    for p in path:
        d = p - pos
        energy += 1 + int(direction != d and direction != 0)
        pos, direction = p, d
    return energy, direction


def features(p, head, path, known, clean, spent):
    """Only charted occupancy and prior movement contribute to this vector."""
    q = path[-1]
    cost, d = travel(p, head, path)
    x, y = q % W, q // W
    horizontal = int(abs(d) == 1)
    snake = d == (1 if (H - 1 - y) % 2 == 0 else -1)
    vertical = d == (-W if x % 2 == 0 else W)
    degree = sum(known.get(v, False) and v not in clean for v in NB[q])
    walls = 4 - len(NB[q]) + sum(v in known and not known[v] for v in NB[q])
    visited = sum(v in clean for v in NB[q])
    ahead = int(q + d in NB[q] and known.get(q + d, False) and q + d not in clean)
    return (
        cost - len(path),
        horizontal,
        int(snake),
        int(vertical),
        degree,
        walls,
        visited,
        ahead,
        int(degree == 0),
        int(degree == 1),
        int(d == -W),
        int(d == 1),
        int(x == 0 or y == 0 or x == W - 1 or y == H - 1),
        int(d in (1, -W)) * (spent / BUDGET - 0.5),
        int(d in (1, -W)) * int(spent > BUDGET * 0.64),
        int(visited > 1 and spent > BUDGET * 0.55),
        int(visited > 1 and d == head),
    )


@dataclass
class Result:
    missed: float
    covered: int
    size: int
    energy: int
    moves: int
    docked: bool
    trace: list


def episode(scenario, key, record=False):
    """Rank equal-length routes via key, reserving a feasible return before each move."""
    floor, size = scenario
    pos, head, spent, moves = HOME, 0, 0, 0
    known = {HOME: True}
    clean = {HOME}
    trace = []
    fallback = ()
    scan(pos, floor, known)
    if record:
        trace.append((pos, spent, set(known), False))

    def move(path, returning):
        nonlocal pos, head, spent, moves
        for q in path:
            assert q in NB[pos] and known[q] and q in floor
            direction = q - pos
            spent += 1 + int(head != 0 and head != direction)
            head = direction
            pos = q
            moves += 1
            clean.add(pos)
            scan(pos, floor, known)
            if record:
                trace.append((pos, spent, set(known), returning))

    while True:
        options = shortest_frontiers(pos, clean, known)
        if len(options) > 1:
            options.sort(
                key=lambda path: key(features(pos, head, path, known, clean, spent)),
                reverse=True,
            )
        for path in options:
            step, d = travel(pos, head, path)
            home = dockroute(path[-1], clean)
            back, _ = travel(path[-1], d, home)
            if spent + step + back <= BUDGET:
                fallback = home
                move(path, False)
                break
        else:
            break
    move(fallback, True)
    assert pos == HOME and spent <= BUDGET and len(clean) <= size
    return Result(
        100 * (size - len(clean)) / size,
        len(clean),
        size,
        spent,
        moves,
        pos == HOME,
        trace,
    )


def score(scenarios, key):
    return mean(episode(s, key).missed for s in scenarios)
