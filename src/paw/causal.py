"""Causal PAW for pulse times: every interval is estimated ``lag`` beats after it ends, from the last ``memory`` pulses."""
from __future__ import annotations

import numpy as np

from .model import PAW, Parameters, _innovations, interval_statistics


def _gain(m, p: Parameters, lag):
    A = np.eye(m) - np.diag(np.full(m - 1, p.a1), -1) - np.diag(np.full(m - 2, p.a2), -2)
    B = np.linalg.solve(A, np.diag(np.sqrt(_innovations(m, p))))
    S = B @ B.T
    s2 = float(np.median(p.s2))
    C = S + 2 * s2 * np.eye(m) - s2 * (np.eye(m, k=1) + np.eye(m, k=-1))
    k = m - 1 - lag
    K = np.linalg.solve(C, np.c_[S[k], S[k] - S[k - 1]])         # gains for the interval and for its change
    c = S[k] - S[k - 1]
    return K, S[k, k] - S[k] @ K[:, 0], c[k] - c[k - 1] - c @ K[:, 1]


def causal(model: PAW, t_s: np.ndarray, lag: int = 3, memory: int = 120, refresh: int = 10, start: int = 40):
    """``t_s``: continuous pulse times. Returns (interval estimate, successive difference, variance of that difference) per
    interval, NaN for the first ``start`` pulses."""
    if model.kind != "intervals":
        raise ValueError("the causal form takes pulse times only")
    x = np.diff(t_s) * 1000
    n = len(x)
    ibi, dif, var = (np.full(n, np.nan) for _ in range(3))
    for a in range(start, n, refresh):                           # parameters from the past only
        m = min(memory - 1, a)
        z = (np.r_[interval_statistics(t_s[a - m:a + 1]), model.fill] - model.z_mean) / model.z_std * model.use
        b = model.base + model.W @ z
        r1, r2 = np.tanh(b[0]), np.tanh(b[1])
        p = Parameters(r1 * (1 - r2), r2, float(np.exp(np.clip(b[2], -3, 11))), np.array([np.exp(np.clip(b[3] + model.offset, -3, 9))]), np.zeros(1))
        K, _, v = _gain(m, p, lag)
        for e in range(a, min(a + refresh, n)):
            w = x[e - m + 1:e + 1]
            mu = w.mean()
            ibi[e - lag], dif[e - lag], var[e - lag] = mu + K[:, 0] @ (w - mu), K[:, 1] @ (w - mu), v
    return ibi, dif, var
