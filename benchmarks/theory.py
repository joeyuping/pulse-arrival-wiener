#!/usr/bin/env python3
"""Tests of the measurement model against the ECG: python benchmarks/theory.py data/beats.npz results/theory.csv.gz results/spectra.csv

On the longest stretch of paired pulses of each recording the delay of every pulse is observed. Tested: is its fast part white
(autocorrelation of its first difference -1/2 at lag 1, 0 at lag 2), is it independent of the rhythm, and does
RMSSD(pulse) = RMSSD(ECG) sqrt(1 + rho) hold.
"""
import sys

import numpy as np
import pandas as pd

from data import load

NFREQ = np.linspace(0, 0.5, 33)


def corr(a, b):
    return np.corrcoef(a, b)[0, 1] if len(a) > 10 and np.std(a) > 0 and np.std(b) > 0 else np.nan


def main(beats, out, out_spectra):
    rows, spec = [], {}
    for q in load(beats):
        r = max(q.runs, key=len, default=[])
        if len(r) < 60:
            continue
        p, d = np.diff(q.train.times_s[r]) * 1000, q.deviation_ms[r]
        dd = np.diff(d)                                          # d_n - d_{n-1}
        e = p - dd                                               # true intervals
        dp, de, d2 = np.diff(p), np.diff(e), np.diff(dd)
        c = dd - dd.mean()
        a1, a2 = (np.sum(c[k:] * c[:-k]) / np.sum(c * c) for k in (1, 2))
        rows.append(dict(rec=q.name, set=q.set, sub=q.subject, act=q.activity, n=len(r), rmssd_e=np.sqrt(np.mean(de**2)), rmssd_p=np.sqrt(np.mean(dp**2)),
                         sdnn_e=e.std(ddof=1), sdnn_p=p.std(ddof=1), s2=np.var(dd) / 2, d2=np.mean(d2**2), ac1=a1, ac2=a2,
                         r_rhythm=corr(dd, e - e.mean()), r_change=corr(d2, de), r_interval_delay=corr(p, dd), r_interval_ecg=corr(p, e)))
        w = np.hanning(65)[:-1]
        P = [np.abs(np.fft.rfft((c[k:k + 64] - c[k:k + 64].mean()) * w)) ** 2 for k in range(0, len(c) - 63, 32)]
        if P:
            key = q.set if q.set != "finger clip" else f"finger {q.activity}"
            spec.setdefault(key, []).append(np.mean(P, 0) / np.sum(w**2) / (np.var(dd) / 2))
    t = pd.DataFrame(rows)
    t["rho"] = 6 * t.s2 / t.rmssd_e**2
    t["ratio"], t["predicted"], t["predicted_d2"] = t.rmssd_p / t.rmssd_e, np.sqrt(1 + t.rho), np.sqrt(1 + t.d2 / t.rmssd_e**2)
    t.to_csv(out, index=False, float_format="%.5g")
    pd.DataFrame({"f": NFREQ, **{k: np.median(v, 0) for k, v in spec.items()}}).to_csv(out_spectra, index=False, float_format="%.5g")
    t["group"] = np.where(t.set == "finger clip", "finger " + t.act, t.set)
    t["err"], t["err_d2"] = 100 * (t.predicted / t.ratio - 1), 100 * (t.predicted_d2 / t.ratio - 1)
    g = t.groupby("group")
    s = g[["n", "rmssd_e", "rho", "ratio", "predicted", "err", "err_d2", "ac1", "ac2", "r_rhythm", "r_change", "r_interval_delay", "r_interval_ecg"]].median()
    s["abs_err"], s["count"] = g.err.apply(lambda x: x.abs().median()), g.size()
    s["r_log"] = g.apply(lambda x: corr(np.log(x.ratio), np.log(x.predicted)))
    print(s.round(3).T.to_string())


if __name__ == "__main__":
    main(*sys.argv[1:4])
