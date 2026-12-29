"""Extensions of the theory (PAW) filter: jitter coupled to the true rhythm, and known (measured) delay references.

Model per window (ms; y = centred PPG IBIs, x = centred true IBIs, n = beat):
    d_n = kappa x_n + sum_j sum_l b_{j,l} r_{j,n-l} + w_n          (slow drift handled by the beta term as before)
    y_n = x_n + d_n - d_{n-1}   =>   Y = A X + (1 - z) (B R + W),   A(f) = 1 + kappa (1 - e^{-i 2 pi f})
The reference part B R is known once b is known, so it is subtracted, y' = y - diff(B R), and
    MMSE estimate   X_hat = H Y',   H = S_E conj(A) / P,   P = |A|^2 S_E + S_N
    error spectrum  S_E S_N / P      (posterior RMSSD / SDNN add it back, as for kappa = 0)
    spectral train  |H_s| = (S_E / P)^(1/2), zero phase: E|H_s Y'|^2 = S_E   (reduces to G^(1/2) for kappa = 0)
The delay removed is cumsum(y - x_hat) (reference part included). With kappa = 0 and no references this is exactly
ppg2ecg.theory.TheoryFilter with the linear parameter map.

Parameters per window from a linear map of the six PPG statistics plus, per reference, its correlation with the
PPG IBIs at lags 0 and 1:  theta = theta_0 + W z~ + b  ->  (a1, a2, log q, log sigma^2, beta[, kappa][, b_{j,l}]).
    kappa = 0.5 tanh(theta_5);   b_{j,l} in ms per unit (references are standardised per window)

References (per beat, raw; standardised per window by `prep_ref`):
    amp    pulse amplitude (systolic peak minus the preceding foot), respiratory-induced amplitude variation
    base   foot value (baseline), respiratory-induced intensity variation
    mc     multi-channel: median over the other PPG channels of their beat-time offset to the input channel
           (minus a 9-beat rolling median), an estimate of the input channel's own fast jitter (wearable only)
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, filtfilt
from torch import nn

from ppg2ecg.calibrated import descriptors
from ppg2ecg.theory import moving_avg

TAPS = (0, 1)


# ------------------------------------------------------------------ references from the waveform
def beat_refs(x, fs, peaks):
    """Raw per-beat amplitude and foot value of PPG ``x`` (systolic peaks up) at peak indices ``peaks``."""
    b, a = butter(2, 8.0 / (fs / 2), "low")
    xf = filtfilt(b, a, np.nan_to_num(x, nan=float(np.nanmedian(x))))
    pk = np.asarray(peaks, int)
    if len(pk) > 2 and np.median(xf[pk]) < np.median(xf):         # peaks are minima: flip
        xf = -xf
    gap = int(np.median(np.diff(pk))) if len(pk) > 2 else int(fs)
    lo = np.r_[max(pk[0] - gap, 0), pk[:-1]]
    foot = np.array([xf[l:p + 1].min() if p > l else xf[p] for l, p in zip(lo, pk)])
    return {"amp": xf[pk] - foot, "base": foot}


def prep_ref(r):
    """Standardise a per-beat reference within a window: remove a 25-beat moving average, robust z-score."""
    r = np.asarray(r, float)
    r = np.where(np.isfinite(r), r, np.nanmedian(r) if np.isfinite(r).any() else 0.0)
    w = np.ones(25)
    r = r - np.convolve(r, w, "same") / np.convolve(np.ones_like(r), w, "same")
    s = 1.4826 * np.median(np.abs(r - np.median(r)))
    return (r - np.median(r)) / (s if s > 1e-9 else 1.0)


def ref_stats(R, y):
    """Per reference: correlation of r_n and r_{n-1} with the PPG IBI ending at beat n."""
    out = []
    for r in R:
        for lag in TAPS:
            a = r[1 - lag: len(r) - lag] if lag else r[1:]
            out.append(float(np.corrcoef(a, y)[0, 1]) if np.std(a) > 0 and np.std(y) > 0 else 0.0)
    return np.array(out)


# ------------------------------------------------------------------ model
class ExtNet(nn.Module):
    def __init__(self, z_mean, z_std, kappa=False, n_refs=0, slow=True):
        super().__init__()
        self.kappa, self.n_refs, self.slow = bool(kappa), int(n_refs), slow
        self.kmax = 0.5 if kappa is True else float(kappa)          # |kappa| bound
        self.register_buffer("zm", torch.tensor(z_mean, dtype=torch.float32))
        self.register_buffer("zs", torch.tensor(z_std, dtype=torch.float32))
        n_out = 5 + int(self.kappa) + self.n_refs * len(TAPS)
        base = [0.5, 0.0, np.log(8.0), np.log(20.0), -0.5] + [0.0] * (n_out - 5)
        self.base = nn.Parameter(torch.tensor(base, dtype=torch.float32))
        self.hyper = nn.Linear(len(z_mean), n_out)
        nn.init.zeros_(self.hyper.weight)
        nn.init.zeros_(self.hyper.bias)

    def theta(self, z):
        return self.base + self.hyper((z - self.zm) / self.zs)

    def forward(self, y, z, R=None, half=False):
        """y: centred PPG IBIs (m,); R: standardised references (n_refs, m+1) -> (x_hat, deviation (m+1,),
        (f, zz, err spectrum), spectral train or None)."""
        th = self.theta(z)
        m = y.shape[0]
        r1, r2 = torch.tanh(th[0]), torch.tanh(th[1])
        a1, a2 = r1 * (1 - r2), r2
        f = torch.fft.rfftfreq(3 * m)
        zz = torch.exp(-2j * np.pi * f)
        S_E = torch.exp(th[2]) / torch.abs(1 - a1 * zz - a2 * zz**2) ** 2
        S_N = 4 * torch.exp(th[3]) * torch.sin(np.pi * f) ** 2
        k = 5
        A = torch.ones_like(zz)
        if self.kappa:
            A = 1 + self.kmax * torch.tanh(th[5]) * (1 - zz)
            k = 6
        yk = y
        if self.n_refs:
            known = torch.zeros(m + 1)
            for j in range(self.n_refs):
                for i, lag in enumerate(TAPS):
                    rl = R[j] if lag == 0 else torch.cat([R[j][:1].repeat(lag), R[j][:-lag]])
                    known = known + th[k + j * len(TAPS) + i] * rl
            yk = y - torch.diff(known)
            yk = yk - yk.mean()
        P = torch.abs(A) ** 2 * S_E + S_N
        H = S_E * torch.conj(A) / P
        pad = torch.cat([yk.flip(0), yk, yk.flip(0)])
        X = torch.fft.rfft(pad)
        cor = torch.fft.irfft(X * H, 3 * m)[m: 2 * m]
        dev = torch.cat([torch.zeros(1), torch.cumsum(y - cor, 0)])
        if self.slow:
            lvl = moving_avg(y)
            dev = dev + th[4] * torch.cat([lvl[:1], lvl])
        hs = torch.fft.irfft(X * torch.sqrt(S_E / P), 3 * m)[m: 2 * m] if half else None
        return cor, dev - dev.mean(), (f, zz, S_E * S_N / P), hs


class ExtFilter:
    """Theory filter with coupling and/or references. ``refs``: names of the per-beat reference columns
    ``ref_<name>`` in the training table; at inference, ``bind(ref_fn)`` supplies them per window."""

    name = "theory_ext"

    def __init__(self, kappa=False, refs=(), seed=42, epochs=60, lr=1e-2, rmssd_weight=2.0, threads=1):
        self.kappa, self.refs = kappa, tuple(refs)
        self.seed, self.epochs, self.lr, self.rw, self.threads = seed, epochs, lr, rmssd_weight, threads
        self.net = None
        self.ref_fn = None

    def _inputs(self, t_s, R_raw):
        t = np.asarray(t_s, float) * 1000
        ibi = np.diff(t)
        c = ibi - ibi.mean()
        R = np.array([prep_ref(r) for r in R_raw]) if self.refs else np.zeros((0, len(t)))
        z = np.r_[descriptors(t_s), ref_stats(R, c)]
        return ibi, c, z, R

    def fit(self, table, fast=True):
        """``fast=True``: every minibatch of 16 windows evaluated together (_fit_fast), same result to float32
        rounding; ``fast=False``: the reference per-window loop."""
        if fast:
            return self._fit_fast(table)
        torch.manual_seed(self.seed)
        torch.set_num_threads(int(os.environ.get("PPG2ECG_TORCH_THREADS", self.threads)))
        segs = []
        for _, g in table.groupby("case", sort=False):
            R_raw = [g[f"ref_{r}"].to_numpy(float) for r in self.refs]
            ibi, c, z, R = self._inputs(g.ppg_time_s.to_numpy(), R_raw)
            y = g.deviation_ms.to_numpy()
            segs.append([torch.tensor(v, dtype=torch.float32) for v in
                         (c, z, ibi - np.diff(y) - ibi.mean(), y - y.mean(), R)])
        Z = np.array([s[1].numpy() for s in segs])
        self.net = ExtNet(Z.mean(0), Z.std(0) + 1e-9, self.kappa, len(self.refs))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        huber = nn.HuberLoss(delta=1.0)

        def rm(v):
            return torch.sqrt(torch.mean(torch.diff(v) ** 2) + 1e-6)

        for _ in range(self.epochs):
            for b0 in range(0, len(segs), 16):
                opt.zero_grad()
                loss = 0.0
                idx = range(b0, min(b0 + 16, len(segs)))
                for i in idx:
                    c, z, e, y, R = segs[i]
                    cor, dev, (f, zz, err), _ = self.net(c, z, R)
                    loss = loss + huber(dev / 20, y / 20)
                    add = 2 * torch.trapezoid(torch.abs(1 - zz) ** 2 * err, f)
                    post = torch.sqrt(torch.mean(torch.diff(cor) ** 2) + add + 1e-6)
                    loss = loss + self.rw * torch.abs(post - rm(e)) / 20
                (loss / len(idx)).backward()
                opt.step()
            sched.step()
        self.net.eval()
        return self

    def _fit_fast(self, table):
        torch.manual_seed(self.seed)
        torch.set_num_threads(int(os.environ.get("PPG2ECG_TORCH_THREADS", self.threads)))
        f32, pad_seq, cat = torch.float32, torch.nn.utils.rnn.pad_sequence, torch.cat
        runs = []
        for _, g in table.groupby("case", sort=False):
            R_raw = [g[f"ref_{r}"].to_numpy(float) for r in self.refs]
            ibi, c, z, R = self._inputs(g.ppg_time_s.to_numpy(), R_raw)
            y = g.deviation_ms.to_numpy()
            runs.append([torch.tensor(v, dtype=f32) for v in (c, z, ibi - np.diff(y) - ibi.mean(), y - y.mean(), R)])
        Z = np.array([r[1].numpy() for r in runs])
        self.net = net = ExtNet(Z.mean(0), Z.std(0) + 1e-9, self.kappa, len(self.refs))
        n_ref = len(self.refs) * len(TAPS)
        k0 = 5 + int(net.kappa)

        def mirror_fft(v):
            return torch.fft.rfft(cat([v.flip(0), v, v.flip(0)]))

        def rms_diff(v, mask):
            d = torch.diff(v, dim=1) ** 2 * mask[:, 1:]
            return torch.sqrt(d.sum(1) / (mask.sum(1) - 1) + 1e-6)

        batches = []
        with torch.no_grad():
            for b0 in range(0, len(runs), 16):
                rb = runs[b0: b0 + 16]
                ms = [r[0].shape[0] for r in rb]
                X, Q, seg, zz, s2, trap = [], [], [], [], [], []
                for i, (c, _, _, _, R) in enumerate(rb):
                    m = c.shape[0]
                    X.append(mirror_fft(c))
                    # spectra of the reference regressors: y' = y - diff(sum_jl b_jl r_j,n-l), centred, is linear in b
                    q = []
                    for j in range(len(self.refs)):
                        for lag in TAPS:
                            rl = R[j] if lag == 0 else cat([R[j][:1].repeat(lag), R[j][:-lag]])
                            d = torch.diff(rl)
                            q.append(mirror_fft(d - d.mean()))
                    Q.append(torch.stack(q, 1) if q else torch.zeros(X[-1].shape[0], 0, dtype=X[-1].dtype))
                    f = torch.fft.rfftfreq(3 * m)
                    seg.append(torch.full((f.shape[0],), i))
                    zz.append(torch.exp(-2j * np.pi * f))
                    s2.append(torch.sin(np.pi * f) ** 2)
                    w = torch.full_like(f, float(f[1] - f[0]))
                    w[0] = w[-1] = w[0] / 2
                    trap.append(w)
                zz_ = cat(zz)
                mask = pad_seq([torch.ones(m) for m in ms], batch_first=True)
                ymask = pad_seq([torch.ones(m + 1) for m in ms], batch_first=True)
                lvl = [moving_avg(r[0]) for r in rb]
                batches.append(dict(
                    ms=ms, nf=[x.shape[0] for x in X], X=cat(X), Q=cat(Q), seg=cat(seg), zz=zz_, zz2=zz_ ** 2,
                    s2=cat(s2), trap=cat(trap), one_m_zz=1 - zz_, one_m_zz2=torch.abs(1 - zz_) ** 2,
                    zs=(torch.stack([r[1] for r in rb]) - net.zm) / net.zs, c=pad_seq([r[0] for r in rb], batch_first=True),
                    mask=mask, y=pad_seq([r[3] for r in rb], batch_first=True) / 20, ymask=ymask,
                    lvl=pad_seq([cat([v[:1], v]) for v in lvl], batch_first=True),
                    target=rms_diff(pad_seq([r[2] for r in rb], batch_first=True), mask)))

        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        for _ in range(self.epochs):
            for b in batches:
                opt.zero_grad()
                th = net.base + net.hyper(b["zs"])                                   # (B, n_out)
                sg = b["seg"]
                r1, r2 = torch.tanh(th[:, 0]), torch.tanh(th[:, 1])
                a1, a2 = (r1 * (1 - r2))[sg], r2[sg]
                S_E = torch.exp(th[:, 2])[sg] / torch.abs(1 - a1 * b["zz"] - a2 * b["zz2"]) ** 2
                S_N = 4 * torch.exp(th[:, 3])[sg] * b["s2"]
                if net.kappa:
                    A = 1 + net.kmax * torch.tanh(th[:, 5])[sg] * b["one_m_zz"]
                    P = torch.abs(A) ** 2 * S_E + S_N
                    H = S_E * torch.conj(A) / P
                else:
                    P = S_E + S_N
                    H = S_E / P
                Xk = b["X"]
                if n_ref:
                    Xk = Xk - (b["Q"] * th[:, k0: k0 + n_ref][sg]).sum(1)
                Ys = torch.split(Xk * H, b["nf"])
                cor = pad_seq([torch.fft.irfft(Ys[i], 3 * m)[m: 2 * m] for i, m in enumerate(b["ms"])], batch_first=True)
                mask, ymask = b["mask"], b["ymask"]
                dev = torch.cat([torch.zeros(cor.shape[0], 1), torch.cumsum((b["c"] - cor) * mask, 1)], 1)
                if net.slow:
                    dev = dev + th[:, 4:5] * b["lvl"]
                dev = (dev - (dev * ymask).sum(1, keepdim=True) / ymask.sum(1, keepdim=True)) * ymask
                a = torch.abs(dev / 20 - b["y"])
                loss = ((torch.where(a < 1.0, 0.5 * a ** 2, a - 0.5) * ymask).sum(1) / ymask.sum(1)).sum()
                add = torch.zeros(cor.shape[0]).index_add(0, sg, b["trap"] * b["one_m_zz2"] * S_E * S_N / P)
                d2 = (torch.diff(cor, dim=1) ** 2 * mask[:, 1:]).sum(1) / (mask.sum(1) - 1)
                post = torch.sqrt(d2 + 2 * add + 1e-6)
                loss = loss + self.rw * torch.abs(post - b["target"]).sum() / 20
                (loss / len(b["ms"])).backward()
                opt.step()
            sched.step()
        self.net.eval()
        return self

    # -------------------------------------------------------------- inference (pipeline-compatible)
    def bind(self, ref_fn):
        """``ref_fn(ppg_times_s) -> list of raw per-beat references`` (one per name in ``refs``)."""
        self.ref_fn = ref_fn
        return self

    def _run(self, t_s, half=False):
        R_raw = self.ref_fn(np.asarray(t_s, float)) if self.refs else []
        ibi, c, z, R = self._inputs(t_s, R_raw)
        with torch.no_grad():
            cor, dev, (f, zz, err), hs = self.net(torch.tensor(c, dtype=torch.float32),
                                                  torch.tensor(z, dtype=torch.float32),
                                                  torch.tensor(R, dtype=torch.float32), half=half)
        return ibi, cor.numpy(), dev.numpy(), f.numpy(), err.numpy(), None if hs is None else hs.numpy()

    def theta(self, t_s):
        R_raw = self.ref_fn(np.asarray(t_s, float)) if self.refs else []
        _, _, z, _ = self._inputs(t_s, R_raw)
        with torch.no_grad():
            return self.net.theta(torch.tensor(z, dtype=torch.float32)).numpy().astype(float)

    def predict_deviation(self, t_s):
        return self._run(t_s)[2].astype(float)

    def posterior_parts(self, t_s, th_fn=None):
        ibi, cor, dev, f, err, _ = self._run(t_s)
        add_d = 2 * np.trapezoid(np.abs(1 - np.exp(-2j * np.pi * f)) ** 2 * err, f)
        add_v = 2 * np.trapezoid(err, f)
        return cor.astype(float) + ibi.mean(), float(add_d), float(add_v)

    def spectral_ibi(self, t_s, th_fn=None):
        ibi, _, _, _, _, hs = self._run(t_s, half=True)
        return hs.astype(float) + ibi.mean()


class RefLookup:
    """Per-recording raw references at arbitrary beat times (nearest detected beat within 150 ms, else NaN)."""

    def __init__(self, times_s, refs: dict, names):
        self.t = np.asarray(times_s, float)
        self.refs = {k: np.asarray(v, float) for k, v in refs.items()}
        self.names = tuple(names)

    def __call__(self, t_s):
        t_s = np.asarray(t_s, float)
        j = np.clip(np.searchsorted(self.t, t_s), 1, len(self.t) - 1)
        near = np.where(np.abs(self.t[j] - t_s) < np.abs(self.t[j - 1] - t_s), j, j - 1)
        bad = np.abs(self.t[near] - t_s) > 0.15
        return [np.where(bad, np.nan, self.refs[n][near]) for n in self.names]


def add_ref_columns(table: pd.DataFrame, lookups: dict, names) -> pd.DataFrame:
    """Add ``ref_<name>`` columns to a training table; ``lookups``: recording name -> RefLookup. The recording of
    a row is its ``case`` up to the run suffix (noisy_runs_table names cases ``<recording>_r<run>_<k>``)."""
    out = table.copy()
    rec = out.case.str.replace(r"_r\d+_\d+$", "", regex=True)
    cols = {n: np.full(len(out), np.nan) for n in names}
    for r, idx in out.groupby(rec).indices.items():
        vals = lookups[r](out.ppg_time_s.to_numpy(float)[idx])
        for n, v in zip(names, vals):
            cols[n][idx] = v
    for n in names:
        out[f"ref_{n}"] = cols[n]
    return out
