#!/usr/bin/env python3
"""How much of the beat-to-beat 'true rhythm' zigzag in the ECG reference is R-peak timing noise?

For every strict-cohort window the stored R peaks (integer samples at 500 Hz) are refined to sub-sample
precision in two independent ways:
  parab     parabola through the three samples around the R-peak extremum (polarity from the median QRS)
  template  cross-correlation of each beat's QRS (+-40 ms) with the window's median QRS, peak refined by a
            parabola on the correlation (uses the whole complex, not the apex sample)
For each version: RMSSD, r_E (lag-1 autocorrelation of the interval differences), and the jitter fraction
w = 6 sigma^2 / RMSSD_P^2 with sigma^2 = (RMSSD_P^2 - RMSSD_E^2)/6. The difference of two timing estimates
measures their combined timing noise: RMSSD of (t1 - t2) intervals^2 / 6 = var of the difference.

    PYTHONPATH="src;benchmarks" python benchmarks/paper_ecg_refine.py [strict|lessstrict]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ppg2ecg.dataset import load_segment

RES = Path(os.environ.get("PPG2ECG_RESULTS", "results")) / "paper" / "ecg_refine"
H = 20  # +-40 ms at 500 Hz


def ac1(x):
    x = np.asarray(x, float) - np.mean(x)
    return float(np.sum(x[1:] * x[:-1]) / np.sum(x * x))


def rmssd(t_ms):
    return float(np.sqrt(np.mean(np.diff(t_ms, 2) ** 2)))


def parab(y, i):
    """Vertex offset of the parabola through y[i-1], y[i], y[i+1]."""
    a, b, c = y[i - 1], y[i], y[i + 1]
    den = a - 2 * b + c
    return 0.0 if den == 0 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))


def refine(ecg, idx):
    ok = (idx > H + 4) & (idx < len(ecg) - H - 5)
    idx = idx[ok]
    W = np.stack([ecg[i - H:i + H + 1] for i in idx])
    W = W - np.median(W, axis=1, keepdims=True)
    tmpl = np.median(W, axis=0)
    sgn = 1.0 if tmpl.max() >= -tmpl.min() else -1.0
    y = sgn * ecg
    # parabolic apex
    tp = np.empty(len(idx))
    for k, i in enumerate(idx):
        j = i - 3 + int(np.argmax(y[i - 3:i + 4]))
        tp[k] = j + parab(y, j)
    # template cross-correlation, lags -4..4 samples
    tm = tmpl - tmpl.mean()
    tt = np.empty(len(idx))
    lags = np.arange(-4, 5)
    for k, i in enumerate(idx):
        cc = np.array([np.dot(tm, ecg[i + L - H:i + L + H + 1] - np.mean(ecg[i + L - H:i + L + H + 1])) for L in lags])
        m = int(np.clip(np.argmax(cc), 1, len(lags) - 2))
        tt[k] = i + lags[m] + parab(cc, m)
    return ok, idx.astype(float), tp, tt


def one(path):
    seg = load_segment(path, load_waveforms=True)
    fs = seg.fs
    ok, t0, tp, tt = refine(seg.ecg, seg.ecg_r_idx)
    tP = seg.ppg_peak_idx[ok].astype(float)
    ms = 1000.0 / fs
    row = {"unit": seg.name}
    rP = rmssd(tP * ms)
    row["rmssd_P"] = rP
    row["ac1_dP"] = ac1(np.diff(tP, 2))
    for lab, t in (("int", t0), ("parab", tp), ("tmpl", tt)):
        r = rmssd(t * ms)
        row[f"rmssd_{lab}"] = r
        row[f"rE_{lab}"] = ac1(np.diff(t, 2))
        row[f"w_{lab}"] = (rP ** 2 - r ** 2) / rP ** 2
    for a, b, (x, y) in (("parab", "tmpl", (tp, tt)), ("int", "tmpl", (t0, tt)), ("int", "parab", (t0, tp))):
        row[f"noisevar_{a}_{b}"] = rmssd((x - y) * ms) ** 2 / 6      # var of the timing difference (white)
        row[f"sd_{a}_{b}"] = float(np.std((x - y) * ms))
    row["n"] = len(t0)
    return row


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "strict"
    root = Path(os.environ["PPG2ECG_STRICT" if which == "strict" else "PPG2ECG_LESS_STRICT"])
    paths = sorted(root.glob("*.npz"))
    rows = []
    for p in paths:
        try:
            rows.append(one(p))
        except Exception as e:  # noqa: BLE001
            print("skip", p.name, e)
    df = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(RES / f"{which}.csv", index=False)
    med = df.median(numeric_only=True)
    pd.set_option("display.width", 200)
    print(f"{which}: {len(df)} windows")
    print(med.round(3).to_string())
    for lab in ("int", "parab", "tmpl"):
        print(lab, "corr(ac1_dP, w) =", round(np.corrcoef(df.ac1_dP, df[f"w_{lab}"])[0, 1], 3),
              " share rE<-0.3:", round(float((df[f"rE_{lab}"] < -0.3).mean()), 3))


if __name__ == "__main__":
    main()
