#!/usr/bin/env python3
"""Is the negative delay-interval coupling in anesthetized patients physiological or ECG fiducial noise?

Strict VitalDB windows: coupling kappa (slope of delay difference on ECG interval difference) with
    sample      R peaks / PPG peaks at the 500 Hz samples (as in the paper)
    refined     parabolic sub-sample refinement of R peaks (ECG) and PPG peaks (8 Hz low-passed PPG)
and the lag structure of cov(delta d_n, delta x_{n+l}), l = -2..2. Pure ECG fiducial noise e_n (variance s2)
predicts cov at lags (-1, 0, +1) = (-1, -2, +3) x s2 ... : delta d_n = -(e_n - e_{n-1}) against delta x.
    PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper PYTHONPATH="src;benchmarks" python benchmarks/paper_coupling_check.py
"""
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from devmodels import RESULTS, STRICT
from ppg2ecg.dataset import load_cohort, load_segment


def refine(y, idx):
    idx = np.asarray(idx, int)
    i = np.clip(idx, 1, len(y) - 2)
    a, b, c = y[i - 1], y[i], y[i + 1]
    den = a - 2 * b + c
    with np.errstate(divide='ignore', invalid='ignore'):
        delta = np.where(den < 0, 0.5 * (a - c) / den, 0.0)      # a maximum: den < 0
    return i + np.clip(np.nan_to_num(delta), -0.5, 0.5)


def coupling(te, tp):
    d = (tp - te) * 1000
    x = np.diff(te) * 1000
    dd, dx = np.diff(d)[1:], np.diff(x)
    ok = np.abs(dx) < 200
    k = np.polyfit(dx[ok], dd[ok], 1)[0]
    lags = {}
    for l in (-2, -1, 0, 1, 2):
        a, b = (dd[: len(dd) - l], dx[l:]) if l >= 0 else (dd[-l:], dx[: len(dx) + l])
        lags[l] = float(np.cov(a, b)[0, 1])
    return k, float(np.corrcoef(dx[ok], dd[ok])[0, 1]), lags, float(np.mean(dx ** 2) / 2)


rows = []
for s in load_cohort(STRICT):
    w = load_segment(STRICT / f"{s.name}.npz", load_waveforms=True)
    fs = w.fs
    e = np.nan_to_num(w.ecg - np.nanmedian(w.ecg))
    sgn = 1.0 if np.median(e[w.ecg_r_idx]) > 0 else -1.0
    b, a = butter(2, 8.0 / (fs / 2), "low")
    p = filtfilt(b, a, np.nan_to_num(w.ppg, nan=float(np.nanmedian(w.ppg))))
    if np.median(p[w.ppg_peak_idx]) < np.median(p):
        p = -p
    te0, tp0 = w.ecg_r_idx / fs, w.ppg_peak_idx / fs
    te1, tp1 = refine(sgn * e, w.ecg_r_idx) / fs, refine(p, w.ppg_peak_idx) / fs
    for lab, te, tp in (("sample", te0, tp0), ("refined", te1, tp1), ("refined ECG only", te1, tp0)):
        k, c, lags, mssd_half = coupling(te, tp)
        rows.append({"unit": s.name, "timing": lab, "kappa": k, "corr": c, "rmssd_ecg": np.sqrt(2 * mssd_half),
                     **{f"cov_lag{l}": v for l, v in lags.items()}})
d = pd.DataFrame(rows)
d.to_csv(RESULTS / "paper" / "coupling_check.csv", index=False)
pd.set_option("display.width", 200, "display.float_format", "{:.3f}".format)
print(d.groupby("timing")[["kappa", "corr", "rmssd_ecg", "cov_lag-2", "cov_lag-1", "cov_lag0", "cov_lag1", "cov_lag2"]].median().to_string())
lo = d[(d.timing == "refined") & (d.rmssd_ecg < d[d.timing == "refined"].rmssd_ecg.median())]
hi = d[(d.timing == "refined") & (d.rmssd_ecg >= d[d.timing == "refined"].rmssd_ecg.median())]
print("refined, low-HRV half: kappa %.3f corr %.3f | high-HRV half: kappa %.3f corr %.3f" % (lo.kappa.median(), lo["corr"].median(), hi.kappa.median(), hi["corr"].median()))
