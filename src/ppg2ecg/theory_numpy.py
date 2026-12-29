"""Theory filter inference in NumPy only (no torch): for edge devices and the default command-line model.

Same model as ppg2ecg.theory.TheoryFilter (see its docstring), evaluated in float64. A trained TheoryFilter is
exported with ``TheoryFilter.export_numpy(path)`` (or ``NumpyTheoryFilter.from_theory``). The file is an .npz of
52 numbers for the default linear map: base (5), W1 (5x6), b1 (5), statistics mean / std (6 + 6), flags; a model
with a hidden layer stores W1 (Hx6), b1 (H), W2 (5xH), b2 (5) instead (H = 16: 214 numbers).
Predictions match the torch model to float32 precision (~1e-4 ms); training needs torch (ppg2ecg.theory).

Per window of n beats the work is three real FFTs of length 3(n-1), a 5x6 matrix product and a 9-tap moving average.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .calibrated import descriptors

MA = 9
KIND = "theory_numpy"
_trapz = getattr(np, "trapezoid", None) or np.trapz      # numpy < 2.0 has only trapz


def _moving_avg(x, k=MA):
    w = np.ones(k)
    return np.convolve(x, w, "same") / np.convolve(np.ones_like(x), w, "same")


class NumpyTheoryFilter:
    """Theory filter (inference only): predict_deviation / posterior_parts / params, as TheoryFilter."""

    name = "theory"

    def __init__(self, base, W1, b1, W2=None, b2=None, zm=None, zs=None, slow=True, gamma=1.0, loss="posterior"):
        self.loss = str(loss)
        self.base, self.W1, self.b1 = (np.asarray(v, float) for v in (base, W1, b1))
        self.W2 = None if W2 is None or np.size(W2) == 0 else np.asarray(W2, float)     # None: linear map
        self.b2 = None if self.W2 is None else np.asarray(b2, float)
        self.zm, self.zs = np.asarray(zm, float), np.asarray(zs, float)
        self.slow, self.gamma = bool(slow), float(gamma)

    # ------------------------------------------------------------------ conversion / IO
    @classmethod
    def from_theory(cls, model) -> "NumpyTheoryFilter":
        """From a trained ppg2ecg.theory.TheoryFilter (needs torch)."""
        net = model.net
        sd = {k: v.detach().cpu().numpy().astype(float) for k, v in net.state_dict().items()}
        gamma = float(net.gamma())
        return cls(sd["base"], sd["hyper.0.weight"], sd["hyper.0.bias"], sd.get("hyper.2.weight"),
                   sd.get("hyper.2.bias"), sd["zm"], sd["zs"], slow=net.slow, gamma=gamma,
                   loss=getattr(model, "loss", "posterior"))

    def save(self, path: str | Path) -> None:
        empty = np.zeros(0)
        np.savez(path, kind=KIND, base=self.base, W1=self.W1, b1=self.b1,
                 W2=empty if self.W2 is None else self.W2, b2=empty if self.W2 is None else self.b2, zm=self.zm,
                 zs=self.zs, slow=self.slow, gamma=self.gamma, loss=self.loss)

    @classmethod
    def load(cls, path: str | Path) -> "NumpyTheoryFilter":
        with np.load(path, allow_pickle=False) as z:
            if str(z["kind"]) != KIND:
                raise ValueError(f"{path} is not a NumPy theory filter (kind={z['kind']!r})")
            return cls(z["base"], z["W1"], z["b1"], z["W2"], z["b2"], z["zm"], z["zs"], bool(z["slow"]),
                       float(z["gamma"]), str(z["loss"]) if "loss" in z.files else "posterior")

    # ------------------------------------------------------------------ model
    def theta(self, z=None) -> np.ndarray:
        """Raw parameters (a1, a2 pre-tanh, log q, log sigma^2, beta) for raw statistics ``z`` (6,); ``None`` gives
        the population default (standardised statistics = 0)."""
        zs = np.zeros(6) if z is None else (np.asarray(z, float) - self.zm) / self.zs
        if self.W2 is None:
            return self.base + self.W1 @ zs + self.b1
        return self.base + self.W2 @ np.tanh(self.W1 @ zs + self.b1) + self.b2

    @staticmethod
    def _spectra(th, n):
        r1, r2 = np.tanh(th[0]), np.tanh(th[1])
        a1, a2 = r1 * (1 - r2), r2
        f = np.fft.rfftfreq(n)
        zz = np.exp(-2j * np.pi * f)
        S_E = np.exp(th[2]) / np.abs(1 - a1 * zz - a2 * zz**2) ** 2
        S_N = 4 * np.exp(th[3]) * np.sin(np.pi * f) ** 2
        return f, S_E, S_N

    @staticmethod
    def _gain(th, n):
        """(f, G, S_N) with G = 1 / (1 + S_N / S_E): finite even when tanh(th[0]) rounds to 1 (AR pole on the unit
        circle), where S_E / (S_E + S_N) is inf/inf at f = 0. See ppg2ecg.theory.TheoryNet.gain."""
        r1, r2 = np.tanh(th[0]), np.tanh(th[1])
        a1, a2 = r1 * (1 - r2), r2
        f = np.fft.rfftfreq(n)
        zz = np.exp(-2j * np.pi * f)
        s2 = np.sin(np.pi * f) ** 2
        S_N = 4 * np.exp(th[3]) * s2
        G = 1 / (1 + 4 * np.exp(th[3] - th[2]) * s2 * np.abs(1 - a1 * zz - a2 * zz**2) ** 2)
        return f, G, S_N

    def _run(self, t_s, gamma=None):
        t = np.asarray(t_s, float) * 1000
        ibi = np.diff(t)
        c = ibi - ibi.mean()
        th = self.theta(descriptors(t_s))
        m = len(c)
        pad = np.concatenate([c[::-1], c, c[::-1]])
        f, G, S_N = self._gain(th, 3 * m)
        cor = np.fft.irfft(np.fft.rfft(pad) * G ** (self.gamma if gamma is None else gamma), 3 * m)[m: 2 * m]
        dev = np.concatenate([[0.0], np.cumsum(c - cor)])
        if self.slow:
            lvl = _moving_avg(c)
            dev = dev + th[4] * np.concatenate([lvl[:1], lvl])
        return ibi, cor, dev - dev.mean(), (f, G, S_N)

    def params(self, t_s) -> dict:
        th = self.theta(descriptors(t_s))
        r1, r2 = np.tanh(th[0]), np.tanh(th[1])
        return {"a1": r1 * (1 - r2), "a2": r2, "q": float(np.exp(th[2])), "sigma2": float(np.exp(th[3])),
                "beta": float(th[4])}

    def predict_deviation(self, ppg_times_s) -> np.ndarray:
        return self._run(ppg_times_s)[2]

    def predict_table(self, table: pd.DataFrame) -> np.ndarray:
        out = np.zeros(len(table))
        t = table.ppg_time_s.to_numpy(float)
        for _, idx in table.groupby("case", sort=False).indices.items():
            out[idx] = self.predict_deviation(t[idx])
        return out

    def posterior_parts(self, ppg_times_s, th_fn=None):
        if th_fn is not None:
            raise NotImplementedError("parameter overrides need the torch model (ppg2ecg.theory)")
        ibi, cor, dev, (f, G, S_N) = self._run(ppg_times_s)
        err = G * S_N
        add_d = 2 * _trapz(np.abs(1 - np.exp(-2j * np.pi * f)) ** 2 * err, f)
        add_v = 2 * _trapz(err, f)
        return cor + ibi.mean(), float(add_d), float(add_v)

    def spectral_ibi(self, ppg_times_s):
        """PPG IBIs (ms) through the square-root Wiener filter G^(1/2): their spectrum is G x PPG spectrum, the
        posterior estimate of the true IBI spectrum. Frequency-domain HRV is measured on these."""
        ibi, half, _, _ = self._run(ppg_times_s, gamma=0.5)
        return half + ibi.mean()

    def posterior_hrv(self, ppg_times_s):
        cor, add_d, add_v = self.posterior_parts(ppg_times_s)
        return (float(np.sqrt(np.mean(np.diff(cor) ** 2) + add_d)), float(np.sqrt(np.var(cor, ddof=1) + add_v)))
