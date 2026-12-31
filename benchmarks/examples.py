#!/usr/bin/env python3
"""The two example recordings of the paper, and what a pulse interval follows in every recording.

    python benchmarks/examples.py data/beats.npz results

Each example is the recording closest to its population's median correlations, among those with at least 200 consecutive pairs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

from data import load
from paw.model import Parameters, hrv_train, mmse


def local(x, k=11):
    return x - pd.Series(x).rolling(k, center=True, min_periods=1).mean().to_numpy()


def run_of(q):
    r = max(q.runs, key=len, default=[])
    if len(r) < 60:
        return None
    p, dd = np.diff(q.train.times_s[r]) * 1000, np.diff(q.deviation_ms[r])
    return p, dd, p - dd


def ar2(x):
    c = x - x.mean()
    g = np.array([np.sum(c[k:] * c[:len(c) - k]) for k in range(3)]) / len(c)
    a = np.linalg.solve([[g[0], g[1]], [g[1], g[0]]], g[1:])
    return a[0], a[1], g[0] - a @ g[1:]


def main(beats, out):
    out, rows, keep, half = Path(out), [], {}, []

    def r(x):
        return np.sqrt(np.mean(np.diff(x) ** 2))

    def measured(w):
        p, dd, e = w
        a1, a2, v = ar2(e)
        return Parameters(a1, a2, v, np.full(len(p) + 1, np.var(dd) / 2), np.zeros(len(p) + 1))

    for q in load(beats):
        w = run_of(q)
        if w is None:
            continue
        p, dd, e = map(local, w)
        rows.append(dict(rec=q.name, set=q.set, act=q.activity, n=len(p) + 1, r_delay=np.corrcoef(p, dd)[0, 1], r_ecg=np.corrcoef(p, e)[0, 1]))
        keep[q.name] = w
        x, par = w[0], measured(w)
        half.append(dict(rec=q.name, set=q.set, act=q.activity, ecg=r(w[2]), ppg=r(x), best_beat_times=r(x - np.diff(mmse(x, par))), hrv_train=r(hrv_train(x, par)[0])))
    t = pd.DataFrame(rows)
    t.to_csv(out / "interval_correlations.csv.gz", index=False, float_format="%.4g")
    print(t.groupby(["set", "act"])[["r_delay", "r_ecg"]].describe(percentiles=[0.25, 0.5, 0.75]).loc[:, (slice(None), ["count", "25%", "50%", "75%"])].round(2).to_string())
    h = pd.DataFrame(half)
    h.to_csv(out / "square_root_test.csv.gz", index=False, float_format="%.4g")
    b = h[["ppg", "best_beat_times", "hrv_train"]].div(h.ecg, axis=0).sub(1).mul(100).assign(set=h.set, act=h.act)
    print("RMSSD bias (%) of the filter with parameters measured from the ECG\n" + b.groupby(["set", "act"]).median().round(1).to_string())
    B, S = [], []
    for name, m in (("Patient in surgery", t.set == "surgery"), ("Healthy adult, sitting", (t.set == "finger clip") & (t.act == "sit"))):
        g = t[m]
        d = (g.r_delay - g.r_delay.median()).abs() + (g.r_ecg - g.r_ecg.median()).abs()
        rec = g.rec[d[g.n >= 200].idxmin()]
        p, dd, e = keep[rec]
        i = slice(60, 105)
        B.append(pd.DataFrame(dict(which=name, beat=np.arange(45), ppg=local(p)[i], ecg=local(e)[i], delay_change=local(dd)[i])))
        par = measured((p, dd, e))
        a1, a2, v, s2 = par.a1, par.a2, par.q, par.s2[0]
        f, _ = welch(p, nperseg=64)

        def spectrum(x):
            return welch(x, nperseg=64, noverlap=32)[1]

        se = 2 * v / np.abs(1 - a1 * np.exp(-2j * np.pi * f) - a2 * np.exp(-4j * np.pi * f)) ** 2
        sn = 2 * 4 * s2 * np.sin(np.pi * f) ** 2
        S.append(pd.DataFrame(dict(which=name, f=f, ppg=spectrum(p), ecg=spectrum(e), model_ppg=se + sn, gain=se / (se + sn),
                                   mmse=spectrum(p - np.diff(mmse(p, par))), hrv=spectrum(hrv_train(p, par)[0])))[1:])
        print(name, rec, f"rho {par.rho:.2f}; RMSSD ECG {r(e):.1f}, PPG {r(p):.1f}, beat times {r(p - np.diff(mmse(p, par))):.1f}, HRV train {r(hrv_train(p, par)[0]):.1f}")
    pd.concat(B).to_csv(out / "examples_beats.csv", index=False, float_format="%.5g")
    pd.concat(S).to_csv(out / "examples_spectra.csv", index=False, float_format="%.5g")


if __name__ == "__main__":
    main(*sys.argv[1:3])
