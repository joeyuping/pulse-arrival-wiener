"""The pulse-arrival Wiener (PAW) filter.

Measurement model, for beat n of a recording:

    pulse time   = heartbeat time + constant + l_n + w_n        w_n ~ N(0, s2_n), independent
    heartbeat intervals: AR(2) process with coefficients a1, a2 and innovation variance q

``l_n`` is the part of the delay that the shape of the pulse predicts, ``s2_n`` the variance of the rest (the jitter), larger
for pulses whose shape is unusual. a1, a2, q, the level of s2 and the weights of ``l_n`` are linear functions of statistics
of the recording. Given these, the best estimate of the heartbeats is linear in the pulse intervals (a Wiener filter with one
gain per beat), and HRV comes from a second linear map whose output has the spectrum of the heartbeats, not a smaller one.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, eigh, solve_triangular, solveh_banded

from .shape import PulseTrain, _spread

N_STAT = 18                                                      # 6 of the intervals + 12 of the pulse shape
KINDS = {"intervals": (False, False), "window": (False, False), "delay": (True, False), "trust": (False, True), "full": (True, True)}
CROP, SCALE_MS = 128, 20.0


def interval_statistics(t_s: np.ndarray) -> np.ndarray:
    """Median interval (s), log SD, log RMSSD, lag-1 autocorrelation of the intervals and of their differences, log(RMSSD / SD)."""
    ibi = np.diff(np.asarray(t_s, float)) * 1000.0
    if len(ibi) < 4:
        return np.zeros(6)
    c, d = ibi - np.median(ibi), np.diff(ibi)
    sd, rm = max(np.std(ibi, ddof=1), 1e-3), max(np.sqrt(np.mean(d**2)), 1e-3)

    def ac1(v):
        return float(np.corrcoef(v[:-1], v[1:])[0, 1]) if len(v) > 3 and np.std(v) > 0 else 0.0

    return np.array([np.median(ibi) / 1000.0, np.log(sd), np.log(rm), ac1(c), ac1(d), np.log(rm / sd)])


def unusualness(shape: np.ndarray) -> np.ndarray:
    """(n, 7): how far the shape of each pulse departs from its neighbours (log scale), from the shape deviations."""
    s = np.array([_spread(np.where(v == 0, np.nan, v)) for v in shape.T])
    u = shape / np.where(np.isfinite(s), s, 1.0)
    a = np.log1p(np.abs(u))
    return np.c_[a[:, :3], a[:, 3], np.minimum(u[:, 3], 0), a[:, 4], np.log1p(np.abs(np.r_[0, np.diff(u[:, 3])]))]


@dataclass
class Parameters:
    """What the filter knows about one recording."""
    a1: float
    a2: float
    q: float                   # variance of the rhythm's innovations, ms^2
    s2: np.ndarray             # jitter variance of every pulse, ms^2
    late: np.ndarray           # delay predicted from the pulse shape, ms

    @property
    def rho(self) -> float:
        """Jitter-to-HRV ratio 6 s2 / RMSSD^2 of the model."""
        return 6 * float(np.median(self.s2)) / ar2_rmssd2(self.a1, self.a2, self.q)


def ar2_variance(a1, a2, q):
    return q * (1 - a2) / ((1 + a2) * ((1 - a2) ** 2 - a1**2))


def ar2_rmssd2(a1, a2, q):
    return 2 * ar2_variance(a1, a2, q) * (1 - a1 / (1 - a2))


def _innovations(m, p):
    """Innovation variances of the AR(2) rhythm; ten times larger for the first two intervals, whose past is unknown."""
    v = np.full(m, p.q)
    v[:2] *= 10
    return v


def mmse(x_ms: np.ndarray, p: Parameters) -> np.ndarray:
    """Best estimate of the delay fluctuation w_n (ms) from the intervals; O(n), by a banded Cholesky factorisation."""
    m = len(x_ms)
    x = x_ms - x_ms.mean() - np.diff(p.late)
    iv = 1 / _innovations(m, p)
    # rows of A D: e_k = d_{k+1} - d_k - a1 (d_k - d_{k-1}) - a2 (d_{k-1} - d_{k-2})
    c = np.zeros((m, 4))                                         # coefficients of d_{k+1}, d_k, d_{k-1}, d_{k-2}
    c[:] = 1, -1 - p.a1, p.a1 - p.a2, p.a2
    c[0], c[1:2] = (1, -1, 0, 0), (1, -1 - p.a1, p.a1, 0)
    e = x.copy()
    e[1:] -= p.a1 * x[:-1]
    e[2:] -= p.a2 * x[:-2]
    n = m + 1
    ab, rhs = np.zeros((4, n)), np.zeros(n)                      # lower band of the precision matrix
    k = np.arange(m)
    for i in range(4):
        r = k + 1 - i
        g = r >= 0
        np.add.at(rhs, r[g], (c[:, i] * iv * e)[g])
        for j in range(i, 4):                                    # column r-(j-i), row r
            h = k + 1 - j
            f = h >= 0
            np.add.at(ab[j - i], h[f], (c[:, i] * c[:, j] * iv)[f])
    ab[0] += 1 / p.s2
    return solveh_banded(ab, rhs, lower=True)


def _covariances(m, p):
    """Of the rhythm (S) and of the pulse intervals (S + jitter)."""
    A = np.eye(m) - np.diag(np.full(m - 1, p.a1), -1) - np.diag(np.full(m - 2, p.a2), -2)
    B = solve_triangular(A, np.diag(np.sqrt(_innovations(m, p))), lower=True)
    S, s2 = B @ B.T, p.s2
    return S, S + np.diag(s2[1:] + s2[:-1]) - np.diag(s2[1:-1], 1) - np.diag(s2[1:-1], -1)


def hrv_train(x_ms: np.ndarray, p: Parameters, usable: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Intervals (ms) for HRV, and the power gamma of the gain that produced them.

    The best estimate of the intervals is ``W x`` with ``W = S (S + N)^-1``. Its variability is too small. ``W^gamma x`` with
    gamma = 1/2 has exactly the covariance of the true intervals if the model holds. Given ``usable`` (one flag per interval),
    gamma is set so that the RMSSD of the output equals the one that the filter expects given the PPG, which training calibrated.
    """
    m, mu = len(x_ms), x_ms.mean()
    x = x_ms - mu - np.diff(p.late)
    S, C = _covariances(m, p)
    L = cholesky(C, lower=True)
    K = solve_triangular(L, solve_triangular(L, S, lower=True).T, lower=True)
    g, V = eigh((K + K.T) / 2, driver="evd")
    g = np.clip(g, 1e-12, 1.0)
    U, c = L @ V, V.T @ solve_triangular(L, x, lower=True)
    gamma = 0.5
    if usable is not None:
        k = np.asarray(usable, bool)
        k = k[1:] & k[:-1]
        if k.sum() >= 20:
            dU = np.diff(U, axis=0)[k]
            G = dU.T @ dU                                        # quadratic form of the mean squared successive difference
            target = (g * c) @ G @ (g * c) + np.sum(np.diag(G) * (g - g**2))

            def excess(y):
                v = g**y * c
                return v @ G @ v - target

            lo, hi = 0.0, 1.0
            if excess(lo) <= 0:
                gamma = lo
            else:
                for _ in range(40):
                    gamma = (lo + hi) / 2
                    lo, hi = (gamma, hi) if excess(gamma) > 0 else (lo, gamma)
    return mu + U @ (g**gamma * c), float(gamma)


@dataclass
class Output:
    deviation_ms: np.ndarray   # estimated delay fluctuation per pulse (timing output: pulse time minus this)
    hrv_ibi_ms: np.ndarray     # intervals for HRV, one per pulse interval
    gamma: float               # power of the gain behind them (1/2 if the model holds exactly)
    parameters: Parameters


class PAW:
    """``kind``: "intervals" (pulse times only), "window" (pulse shape sets one gain per recording), "delay", "trust" or "full" (pulse shape as delay cue, as trust cue, both)."""

    def __init__(self, kind: str = "full", seed: int = 42, epochs: int = 20, batch: int = 32, weight_decay: float = 0.0):
        self.kind, self.seed, self.epochs, self.batch, self.weight_decay = kind, seed, epochs, batch, weight_decay
        self.timing_point = "peak"      # where a pulse is timed in the recordings that the filter was trained on

    @property
    def shape(self):
        return self.kind != "intervals"

    # ------------------------------------------------------------------------------------------------- inference
    def _stats(self, t_s, descriptors):
        z = np.where(np.isfinite(descriptors), descriptors, self.fill)
        return (np.r_[interval_statistics(t_s), np.clip(z, self.lo, self.hi)] - self.z_mean) / self.z_std

    def parameters(self, train: PulseTrain) -> Parameters:
        z = self._stats(train.continuous_s, train.descriptors) * self.use
        b = self.base + self.W @ z
        r1, r2 = np.tanh(b[0]), np.tanh(b[1])
        n = len(train.times_s)
        ls, late = np.full(n, b[3]), np.zeros(n)
        if KINDS[self.kind][1]:
            ls = ls + (unusualness(train.shape) - self.u_mean) / self.u_std @ self.w
        if KINDS[self.kind][0]:
            late = 10 * (train.shape / self.o_std) @ (self.a + self.A @ z)
        return Parameters(r1 * (1 - r2), r2, float(np.exp(np.clip(b[2], -3, 11))), np.exp(np.clip(ls, -3, 9)), late)

    def run(self, train: PulseTrain, p: Parameters | None = None) -> Output:
        p = self.parameters(train) if p is None else p
        x = np.diff(train.continuous_s) * 1000
        return Output(mmse(x, p) + p.late, *hrv_train(x, p, train.ok), p)

    # -------------------------------------------------------------------------------------------------- training
    ARRAYS = ("base", "W", "w", "a", "A", "use", "z_mean", "z_std", "u_mean", "u_std", "o_std", "fill", "lo", "hi")

    def n_parameters(self) -> int:
        d, t = KINDS[self.kind]
        return 4 + 4 * int(self.use.sum()) + 7 * t + (6 + 6 * N_STAT) * d

    def fit(self, data):
        """``data``: (PulseTrain, deviations ms, runs) per recording."""
        import torch
        from torch import nn

        torch.set_num_threads(1)
        F = torch.float32
        delay, trust = KINDS[self.kind]
        z = np.array([p.descriptors for p, _, _ in data])
        z[~np.isfinite(z)] = np.nan
        self.fill = np.nanmedian(z, 0)
        self.lo, self.hi = np.nanpercentile(z, [0.5, 99.5], axis=0)
        U = [unusualness(p.shape) for p, _, _ in data]
        u = np.concatenate(U)
        self.u_mean, self.u_std = u.mean(0), u.std(0) + 1e-9
        self.o_std = np.concatenate([p.shape for p, _, _ in data]).std(0) + 1e-9
        self.use = np.ones(N_STAT) if self.shape else np.r_[np.ones(6), np.zeros(N_STAT - 6)]
        items = []
        for (p, y, runs), uu in zip(data, U):
            d = np.clip(np.where(np.isfinite(p.descriptors), p.descriptors, self.fill), self.lo, self.hi)
            for r in runs:
                st = np.r_[interval_statistics(p.times_s[r]), d]
                for k in range(0, len(r), CROP):
                    s = r[k:k + CROP]
                    if len(s) >= 30:
                        x = np.diff(p.times_s[s]) * 1000
                        items.append((x - x.mean(), st, (uu[s] - self.u_mean) / self.u_std, y[s] - y[s].mean(), p.shape[s] / self.o_std,
                                      np.sqrt(np.mean(np.diff(x - np.diff(y[s])) ** 2))))
        Z = np.array([i[1] for i in items])
        self.z_mean, self.z_std = Z.mean(0), Z.std(0) + 1e-9
        items.sort(key=lambda i: len(i[0]))

        def pad(v):
            m = max(map(len, v))
            return torch.tensor(np.array([np.concatenate([a, np.zeros((m - len(a),) + a.shape[1:])]) for a in v]), dtype=F)

        batches = []
        for i in range(0, len(items), self.batch):
            b = items[i:i + self.batch]
            batches.append((pad([t[0] for t in b]), torch.tensor((np.array([t[1] for t in b]) - self.z_mean) / self.z_std * self.use, dtype=F),
                            pad([t[2] for t in b]), pad([t[3] for t in b]), pad([t[4] for t in b]),
                            pad([np.ones(len(t[3])) for t in b]), torch.tensor([t[5] for t in b], dtype=F)))
        torch.manual_seed(self.seed)
        q = {"base": nn.Parameter(torch.tensor([0.5, 0.0, np.log(8.0), np.log(20.0)], dtype=F)), "W": nn.Parameter(torch.zeros(4, N_STAT)),
             "w": nn.Parameter(torch.zeros(7)), "a": nn.Parameter(torch.zeros(6)), "A": nn.Parameter(torch.zeros(6, N_STAT))}
        active = [q["base"], q["W"]] + [q["w"]] * trust + [q["a"], q["A"]] * delay
        opt = torch.optim.AdamW(active, lr=1e-2, weight_decay=self.weight_decay)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        g = np.random.default_rng(self.seed)
        for _ in range(self.epochs):
            for i in g.permutation(len(batches)):
                x, z, u, y, o, mk, target = batches[i]
                opt.zero_grad()
                late = 10 * (o * (q["a"] + z @ q["A"].T)[:, None]).sum(-1) * mk
                d, xh, vdd = _posterior(torch, x - (late[:, 1:] - late[:, :-1]) * mk[:, 1:], q["base"] + z @ q["W"].T, u @ q["w"], mk)
                d = d + late
                d = (d - (d * mk).sum(1, keepdim=True) / mk.sum(1, keepdim=True)) * mk
                e = (d - y).abs() / SCALE_MS
                huber = (torch.where(e < 1, 0.5 * e * e, e - 0.5) * mk).sum(1) / mk.sum(1)
                m3 = mk[:, 2:] * mk[:, 1:-1] * mk[:, :-2]
                r = torch.sqrt((((xh[:, 1:] - xh[:, :-1]) ** 2 + vdd) * m3).sum(1) / m3.sum(1) + 1e-6)
                (huber + 2 * (r - target).abs() / SCALE_MS).mean().backward()
                nn.utils.clip_grad_norm_(active, 5.0)
                opt.step()
            sch.step()
        for k, v in q.items():
            setattr(self, k, v.detach().numpy().astype(float))
        return self

    # ----------------------------------------------------------------------------------------------------- files
    def save(self, path):
        np.savez(path, kind=self.kind, timing_point=self.timing_point, **{k: getattr(self, k) for k in self.ARRAYS})

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            m = cls(str(z["kind"]))
            m.timing_point = str(z["timing_point"]) if "timing_point" in z.files else "peak"
            for k in cls.ARRAYS:
                setattr(m, k, z[k])
        return m


def _posterior(torch, x, theta, log_s2_beat, mask):
    """Posterior mean of the delays, of the intervals, and the posterior variance of successive interval differences."""
    r1, r2 = torch.tanh(theta[:, 0]), torch.tanh(theta[:, 1])
    a1, a2 = r1 * (1 - r2), r2
    m = x.shape[1]
    n = m + 1
    ls = (theta[:, 3:4] + log_s2_beat).clamp(-3, 9)
    lq = theta[:, 2:3].expand(-1, m).clamp(-3, 11)
    I, Im = torch.eye(n), torch.eye(m)
    D = I[1:] - I[:-1]
    A = Im - a1[:, None, None] * torch.diag(torch.ones(m - 1), -1) - a2[:, None, None] * torch.diag(torch.ones(m - 2), -2)
    AD = A @ D
    iq = torch.exp(-lq) * mask[:, 1:] * mask[:, :-1]
    iq = torch.cat([iq[:, :2] * 0.1, iq[:, 2:]], 1)
    prec = AD.transpose(1, 2) @ (iq[:, :, None] * AD) + torch.diag_embed(torch.exp(-ls) * mask + (1 - mask))
    rhs = AD.transpose(1, 2) @ (iq[:, :, None] * (A @ x[:, :, None]))
    L = torch.linalg.cholesky(prec + 1e-5 * I)
    d = torch.cholesky_solve(rhs, L)[:, :, 0]
    C = torch.cholesky_inverse(L)
    v0, v1, v2 = (torch.diagonal(C, k, 1, 2) for k in (0, 1, 2))
    vdd = v0[:, 2:] + 4 * v0[:, 1:-1] + v0[:, :-2] - 4 * v1[:, 1:] - 4 * v1[:, :-1] + 2 * v2
    return d, x - (d[:, 1:] - d[:, :-1]), vdd
