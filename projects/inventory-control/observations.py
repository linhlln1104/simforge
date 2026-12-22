"""The ordering rule sees the announced calendar and information through yesterday."""

import numpy as np

DAYS = 56
MAX_ORDER = 55


def order_quantity(w, t, m, old, recent, fast, slow, last, previous):
    """Weights are per candidate. Calendar, demand history and stocks are per scenario."""
    noise = np.sqrt(m)
    # Shared information. Only the calendar and past demand are known at order time.
    forecast = np.maximum(1, m * (1 + w[2] * fast + w[3] * slow + w[4] * last + w[5] * previous))
    risk = np.maximum(old - forecast + 0.65 * np.sqrt(forecast), 0.0)
    target = forecast + w[0] * np.sqrt(forecast) + w[1] + w[6] * risk
    target += w[7] * (t == DAYS - 1) * noise + w[8] * (t == DAYS - 2) * noise
    target += w[9] * np.abs(fast - slow) * m + w[10] * noise * (m > 20) + w[11] * old
    return np.rint(target - old - recent).clip(0, MAX_ORDER)
