"""Calibration of two routing heuristics on development maps."""

from itertools import product

from simforge.robot_coverage.env import floorplan, score

PARAMS = {"b1": (1, 1, 4.5), "b2": (2, 1)}
LABELS = {"b1": "Zigzag", "b2": "Nearest frontier"}


def zigzag(axis, reverse, weight):
    def key(x):
        turns, h, snake, vert, degree = x[:5]
        aligned = h if axis == 0 else 1 - h
        forward = snake if axis == 0 else vert
        return (
            aligned * (2 + 2 * (forward != reverse)) - weight * turns,
            -turns,
            -degree,
        )

    return key


def nearest(tie, axis):
    def key(x):
        turns, h, _, _, degree, walls, visited, ahead = x[:8]
        strategy = (-degree, walls + visited, ahead, -abs(degree - 1))[tie]
        return (-turns, strategy, h if axis == 0 else 1 - h, -degree)

    return key


def tune():
    train = [floorplan(i) for i in range(1000, 1032)]
    val = [floorplan(i) for i in range(2000, 2064)]
    both = {}
    for name, f, grid in [
        ("b1", zigzag, product(range(2), range(2), (0.5, 2.5, 4.5))),
        ("b2", nearest, product(range(4), range(2))),
    ]:
        choices = sorted((score(train, f(*p)), p) for p in grid)
        candidates = sorted((score(val, f(*p)), p) for _, p in choices[:4])
        both[name] = candidates[0][1]
    return both


if __name__ == "__main__":
    fitted = tune()
    print(fitted)
    if fitted != PARAMS:
        raise SystemExit("Baseline calibration differs from frozen parameters")
