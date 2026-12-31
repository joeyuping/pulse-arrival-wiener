#!/usr/bin/env python3
"""Causal form and computing time: python benchmarks/extras.py data/beats.npz outputs results"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data import load
from paw.causal import causal
from paw.hrv import hrv_metrics
from paw.model import PAW, hrv_train, mmse
from paw.shape import edit_intervals


def rmssd(x):
    d = np.diff(edit_intervals(x))
    d = d[np.isfinite(d)]
    return np.sqrt(np.mean(d**2)) if len(d) >= 20 else np.nan


def causal_surgery(recs, out):
    rows = []
    for k in range(5):
        m = PAW.load(out / f"model_paw_intervals_cv{k}.npz")
        for q in recs:
            if q.set == "surgery" and q.fold == k:
                _, d, v = causal(m, q.train.continuous_s)
                ok = np.r_[False, q.train.ok[1:] & q.train.ok[:-1]] & np.isfinite(d)
                rows.append(dict(rec=q.name, rmssd_ref=rmssd(q.ecg_ibi_ms), causal=np.sqrt(np.mean(d[ok] ** 2 + v[ok])) if ok.sum() >= 20 else np.nan,
                                 batch=rmssd(np.where(q.train.ok, m.run(q.train).hrv_ibi_ms, np.nan))))
    return rows


def timing(recs, out, n=40):
    qs = [q for q in recs if q.set == "surgery"][:n]
    r = []
    for kind in ("intervals", "full"):
        m = PAW.load(out / f"model_paw_{kind}_all.npz")
        for q in qs:
            x = np.diff(q.train.continuous_s) * 1000
            t0 = time.perf_counter()
            p = m.parameters(q.train)
            t1 = time.perf_counter()
            mmse(x, p)
            t2 = time.perf_counter()
            hrv_train(x, p, q.train.ok)
            r.append(dict(kind=kind, beats=len(x), parameters_ms=1e3 * (t1 - t0), beat_times_ms=1e3 * (t2 - t1), hrv_train_ms=1e3 * (time.perf_counter() - t2),
                          n_parameters=m.n_parameters()))
    return r


if __name__ == "__main__":
    recs, out, res = load(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    c = pd.DataFrame(causal_surgery(recs, out))
    c.to_csv(res / "causal.csv.gz", index=False, float_format="%.5g")
    print({k: round(float(100 * (c[k] / c.rmssd_ref - 1).abs().median()), 1) for k in ("causal", "batch")})
    t = pd.DataFrame(timing(recs, out))
    t.to_csv(res / "timing.csv", index=False, float_format="%.4g")
    print(t.groupby("kind").median().round(3).to_string())
