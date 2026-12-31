"""Auto-adaptation of a trained PAW filter to a new population, from its PPG alone.

White jitter changes the autocovariance of the pulse intervals only at lags 0 and 1; the AR(2) rhythm shapes all lags. Fitting
both to lags 0..10 gives a rough, training-free estimate of the jitter-to-HRV ratio rho of a recording. Medians over many
recordings are stable, and one offset on log(s2) makes the filter's own median log(rho) agree with them.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .model import PAW, ar2_rmssd2, ar2_variance

LAGS = 11


def _acov(x, ok):
    x = np.where(ok, x - x[ok].mean(), np.nan)
    return np.array([np.nanmean(x[k:] * x[:len(x) - k]) for k in range(LAGS)])


def training_free_log_rho(x_ms: np.ndarray, ok: np.ndarray) -> float:
    g = _acov(np.asarray(x_ms, float), np.asarray(ok, bool))
    scale = g[0]

    def parts(th):
        r1, r2 = np.tanh(th[0]), np.tanh(th[1])
        a1, a2, q = r1 * (1 - r2), r2, np.exp(np.clip(th[2], -12, 3))
        c = np.empty(LAGS)
        c[0] = ar2_variance(a1, a2, q)
        c[1] = c[0] * a1 / (1 - a2)
        for k in range(2, LAGS):
            c[k] = a1 * c[k - 1] + a2 * c[k - 2]
        return a1, a2, q, c, np.exp(np.clip(th[3], -12, 3))

    def cost(th):
        *_, c, s = parts(th)
        c = c.copy()
        c[0] += 2 * s
        c[1] -= s
        return c - g / scale

    best = min((least_squares(cost, s, max_nfev=200) for s in ([0.5, 0, -1, -2], [1.2, -0.5, -2, -1], [0, 0, -1, -4])), key=lambda r: r.cost)
    a1, a2, q, _, s = parts(best.x)
    return float(np.clip(np.log(6 * s / ar2_rmssd2(a1, a2, q)), -6, 6))


def offset_evidence(model: PAW, train) -> tuple[float, float]:
    """(training-free log rho, log rho of the filter without offset) of one recording."""
    p = model.parameters(train)
    x = np.diff(train.continuous_s) * 1000 - np.diff(p.late)
    return training_free_log_rho(x, train.ok), float(np.log(p.rho)) - model.offset


def population_offset(evidence) -> float:
    e = np.asarray(evidence, float)
    return float(np.median(e[:, 0]) - np.median(e[:, 1]))


def own_offset(population: float, own: tuple[float, float], seconds: float, tau: float = 480.0) -> float:
    """Shrink the recording's own noisy estimate toward the population's."""
    return population + seconds / (seconds + tau) * ((own[0] - own[1]) - population)
