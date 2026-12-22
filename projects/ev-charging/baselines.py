"""Fixed charging rules. Priorities are recomputed for each marginal power block."""

import numpy as np

LABELS = {"b1": "Earliest departure", "b2": "Least slack"}


def priority(mode, d, slack):
    # Rates are 2, 3 or 4 blocks per step. In twelfths, a one-unit
    # difference in laxity must outweigh every possible deadline difference.
    ticks = np.rint(slack * 12)
    if mode == "b1":  # earliest departure, tie break on urgency
        return -d * 1000 - ticks
    if mode == "b2":  # least laxity, tie break on earliest departure
        return -ticks * 100 - d
    raise ValueError(f"Unknown reference rule {mode}")
