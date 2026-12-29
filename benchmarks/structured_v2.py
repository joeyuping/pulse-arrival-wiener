#!/usr/bin/env python3
"""Theory-structured filter v2: beat times and HRV each optimal, plus the slow delay coupling.

Delay estimate per beat = fast part + slow part
    fast   corrected IBI spectrum = G^gamma x PPG IBI spectrum, G = S_E / (S_E + S_N) (structured_wiener.py);
           the fast delay is what the filter removes
    slow   beta x (9-beat moving average of the PPG IBI - window mean): pulse arrival drifts with heart-period
           level (baroreflex/blood-pressure coupling); changes beat times, barely the IBIs
Per-window parameters (a1, a2, log q, log sigma^2, beta) from the six PPG statistics (base + MLP).

Variants (patient-level 5-fold CV):
    v1_unbiased   gamma learned, no slow term, Huber + RMSSD loss            (structured_wiener.py, for reference)
    slow_unbiased gamma learned + slow term, Huber + RMSSD loss
    slow_mmse     gamma = 1 (beat-time optimal) + slow term, Huber loss only; HRV computed two ways:
                    from the corrected beat times (biased low by construction), and
                    as the posterior expectation: RMSSD^2 = mean(diff(I_hat)^2) + 2 int |1-e^{-i2pi f}|^2 G S_N df,
                    SDNN^2 = var(I_hat) + 2 int G S_N df (the variance the smoother removed, added back)

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper python benchmarks/structured_v2.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
from torch import nn

from devmodels import RESULTS, dev_table
from ppg2ecg.hrv import series_rmssd_sdnn
from ppg2ecg.calibrated import descriptors
from ppg2ecg.evaluation import case_folds, score_predictions
from ppg2ecg.theory import TheoryFilter

OUT = RESULTS / "structured_v2"
SEEDS = tuple(int(s) for s in os.environ.get("SV2_SEEDS", "42").split(","))
MA = 9


def moving_avg(x, k=MA):
    """Centred moving average with edge renormalisation (torch or numpy)."""
    if isinstance(x, np.ndarray):
        w = np.ones(k)
        return np.convolve(x, w, "same") / np.convolve(np.ones_like(x), w, "same")
    w = torch.ones(1, 1, k) / k
    num = torch.nn.functional.conv1d(x[None, None], w, padding=k // 2)[0, 0]
    den = torch.nn.functional.conv1d(torch.ones_like(x)[None, None], w, padding=k // 2)[0, 0]
    return num / den


class Net(nn.Module):
    def __init__(self, z_mean, z_std, slow, gamma):
        super().__init__()
        self.slow, self.fixed_gamma = slow, gamma
        self.register_buffer("zm", torch.tensor(z_mean, dtype=torch.float32))
        self.register_buffer("zs", torch.tensor(z_std, dtype=torch.float32))
        self.base = nn.Parameter(torch.tensor([0.5, 0.0, np.log(8.0), np.log(20.0), -0.5], dtype=torch.float32))
        h = int(os.environ.get("THEORY_HIDDEN", 0))      # 0: linear parameter map (default), 16: the earlier MLP
        self.hyper = nn.Sequential(nn.Linear(6, 5)) if h == 0 else nn.Sequential(nn.Linear(6, h), nn.Tanh(), nn.Linear(h, 5))
        nn.init.zeros_(self.hyper[-1].weight)
        nn.init.zeros_(self.hyper[-1].bias)
        self.log_gamma = nn.Parameter(torch.tensor(np.log(0.5), dtype=torch.float32))

    def gamma(self):
        return torch.tensor(float(self.fixed_gamma)) if self.fixed_gamma is not None else torch.exp(self.log_gamma)

    def spectra(self, th, n):
        r1, r2 = torch.tanh(th[0]), torch.tanh(th[1])
        a1, a2 = r1 * (1 - r2), r2
        f = torch.fft.rfftfreq(n)
        zz = torch.exp(-2j * np.pi * f)
        S_E = torch.exp(th[2]) / torch.abs(1 - a1 * zz - a2 * zz**2) ** 2
        S_N = 4 * torch.exp(th[3]) * torch.sin(np.pi * f) ** 2
        return f, zz, S_E, S_N

    def forward(self, ibi_c, z, th_fn=None):
        """centred PPG IBIs (m,) -> (corrected centred IBIs (m,), delay estimate per beat (m+1,), extras).

        ``th_fn(th, net)`` may replace the per-window parameters (a1, a2, log q, log sigma^2, beta), e.g. to plug
        in a measured jitter variance."""
        th = self.base + self.hyper((z - self.zm) / self.zs)
        if th_fn is not None:
            th = th_fn(th, self)
        m = ibi_c.shape[0]
        pad = torch.cat([ibi_c.flip(0), ibi_c, ibi_c.flip(0)])
        f, zz, S_E, S_N = self.spectra(th, 3 * m)
        G = S_E / (S_E + S_N)
        cor = torch.fft.irfft(torch.fft.rfft(pad) * G ** self.gamma(), 3 * m)[m: 2 * m]
        fast = torch.cat([torch.zeros(1), torch.cumsum(ibi_c - cor, 0)])        # delay removed by the filter
        dev = fast
        if self.slow:
            lvl = moving_avg(ibi_c)
            dev = dev + th[4] * torch.cat([lvl[:1], lvl])
        return cor, dev - dev.mean(), (f, zz, G, S_N)


class StructuredV2:
    def __init__(self, slow=True, gamma=None, rmssd_weight=2.0, seed=42, epochs=60, lr=1e-2, post_loss=False):
        self.slow, self.gamma, self.rw, self.seed, self.epochs, self.lr = slow, gamma, rmssd_weight, seed, epochs, lr
        self.post_loss = post_loss          # RMSSD loss on the posterior HRV estimate instead of the beat times

    @staticmethod
    def _prep(t_s):
        t = np.asarray(t_s, float) * 1000
        ibi = np.diff(t)
        return ibi, ibi - ibi.mean(), descriptors(t_s)

    def fit(self, table):
        """Trained by ppg2ecg.theory.TheoryFilter's vectorised trainer (identical parameters, loss and data order;
        learned gamma when gamma is None), then held in this class's Net."""
        tf = TheoryFilter(slow=self.slow, gamma=self.gamma, rmssd_weight=self.rw, seed=self.seed, epochs=self.epochs,
                          lr=self.lr, post_loss=self.post_loss, threads=4, loss="posterior",
                          hidden=int(os.environ.get("THEORY_HIDDEN", 0)))
        tf.fit(table)
        sd = tf.net.state_dict()
        self.net = Net(sd["zm"].numpy(), sd["zs"].numpy(), self.slow, self.gamma)
        self.net.load_state_dict(sd)
        return self

    def save(self, path):
        torch.save({"kind": "structured_v2", "kw": {"slow": self.slow, "gamma": self.gamma, "rmssd_weight": self.rw,
                                                    "seed": self.seed, "post_loss": self.post_loss},
                    "state_dict": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path):
        """Any saved theory filter (this class or ppg2ecg.theory.TheoryFilter, linear or MLP map) as a TheoryFilter,
        which has the same interface (predict_deviation, posterior_parts(th_fn=...), posterior_hrv, ...)."""
        from ppg2ecg.theory import TheoryFilter

        return TheoryFilter.load(path)

    def _run(self, t_s, th_fn=None):
        ibi, c, z = self._prep(t_s)
        with torch.no_grad():
            cor, dev, ex = self.net(torch.tensor(c, dtype=torch.float32), torch.tensor(z, dtype=torch.float32),
                                    th_fn)
        return ibi, cor.numpy(), dev.numpy(), ex

    def predict_deviation(self, t_s):
        return self._run(t_s)[2].astype(float)

    def predict_table(self, table):
        out = np.zeros(len(table))
        t = table.ppg_time_s.to_numpy(float)
        for _, idx in table.groupby("case", sort=False).indices.items():
            out[idx] = self.predict_deviation(t[idx])
        return out

    def posterior_parts(self, t_s, th_fn=None):
        """(corrected IBIs in ms, MSSD and variance the smoother removed): the pieces of the posterior HRV."""
        ibi, cor, dev, (f, zz, G, S_N) = self._run(t_s, th_fn)
        f, G, S_N = f.numpy(), G.numpy(), S_N.numpy()
        err = G * S_N                                       # MMSE error spectrum of the IBI estimate (gamma = 1)
        add_d = 2 * np.trapezoid(np.abs(1 - np.exp(-2j * np.pi * f)) ** 2 * err, f)
        add_v = 2 * np.trapezoid(err, f)
        return cor.astype(float) + ibi.mean(), float(add_d), float(add_v)

    def posterior_hrv(self, t_s, th_fn=None):
        """(RMSSD, SDNN) in ms as posterior expectations: smoothed estimate + the variance the smoother removed."""
        cor, add_d, add_v = self.posterior_parts(t_s, th_fn)
        return (float(np.sqrt(np.mean(np.diff(cor) ** 2) + add_d)), float(np.sqrt(np.var(cor, ddof=1) + add_v)))


VARIANTS = {"v1_unbiased": dict(slow=False, gamma=None, rmssd_weight=2.0),
            "slow_unbiased": dict(slow=True, gamma=None, rmssd_weight=2.0),
            "slow_mmse": dict(slow=True, gamma=1.0, rmssd_weight=0.0),
            "slow_mmse_post": dict(slow=True, gamma=1.0, rmssd_weight=2.0, post_loss=True)}
if os.environ.get("SV2_VARIANTS"):
    VARIANTS = {k: VARIANTS[k] for k in os.environ["SV2_VARIANTS"].split(",")}


def rmssd(ibi):
    return series_rmssd_sdnn(ibi)[0]                # NeuroKit2 (ECG reference of the posterior ablation)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = dev_table()
    folds = case_folds(table, 5)
    rows = []
    for seed in SEEDS:
        for k in range(5):
            tr, te = table[folds != k], table[folds == k]
            for name, kw in VARIANTS.items():
                m = StructuredV2(seed=seed, **kw).fit(tr)
                for r in score_predictions(te, m.predict_table(te), name):
                    if r["stage"] == "learned_corrected":
                        rows.append({**r, "variant": name, "hrv_from": "beat_times", "seed": seed, "fold": k,
                                     "gamma": float(m.net.gamma())})
                if name.startswith("slow_mmse"):
                    for case, g in te.groupby("case", sort=False):
                        e_ibi = np.diff(g.ecg_time_s.to_numpy()) * 1000
                        r_hat, s_hat = m.posterior_hrv(g.ppg_time_s.to_numpy())
                        rows.append({"case": case, "variant": name, "hrv_from": "posterior", "seed": seed, "fold": k,
                                     "abs_err_rmssd_ms": abs(r_hat - rmssd(e_ibi)), "err_rmssd_ms": r_hat - rmssd(e_ibi),
                                     "abs_err_sdnn_ms": abs(s_hat - series_rmssd_sdnn(e_ibi)[1])})
            print(f"  seed {seed} fold {k}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / os.environ.get("SV2_FILE", "by_case.csv"), index=False)
    pd.set_option("display.width", 220, "display.float_format", "{:.3f}".format)
    print(d.groupby(["variant", "hrv_from"])[["abs_err_rmssd_ms", "err_rmssd_ms", "abs_err_sdnn_ms", "beat_time_rmse_ms",
                                               "ibi_rmse_ms"]].mean().to_string())


if __name__ == "__main__":
    main()
