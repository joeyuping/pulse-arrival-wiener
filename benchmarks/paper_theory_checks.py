#!/usr/bin/env python3
"""Direct tests of the measurement model behind the theory filter, with the ECG as ground truth.

Model: t^P_n = t^E_n + dbar + d_n, so I^P_n = I^E_n + (d_n - d_{n-1}); d = slow drift + fast jitter, the fast part
white with variance sigma^2 and independent of the true IBIs. Testable consequences, per window (paired beats):

    T1  whiteness       successive delay differences e_n = d_n - d_{n-1} have lag-1 autocorrelation -1/2 and lag-2 0
                        (fast part: d minus its 9-beat centred moving average, the filter's slow term)
    T2  inflation law   RMSSD_P^2 = RMSSD_E^2 + Var(d_n - 2 d_{n-1} + d_{n-2})  (+ 2 x cross term, 0 if independent);
                        jitter-to-HRV ratio rho = Var(second difference of d) / RMSSD_E^2;  RMSSD_P / RMSSD_E = sqrt(1 + rho)
                        for white jitter Var(second difference) = 6 sigma^2 and SDNN_P^2 - SDNN_E^2 = 2 sigma^2
    T3  spectrum        periodogram of e (beat-frequency, cycles/beat), normalised by the fast-jitter variance, against
                        4 sin^2(pi f) (white jitter) - averaged over windows

Cohorts: strict VitalDB (412 windows, one-to-one beat pairing) and the wearable dataset (pleth_2 matched to the
annotated R peaks; sit / walk / run).

    PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper PYTHONPATH="src;benchmarks" python benchmarks/paper_theory_checks.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from devmodels import RESULTS, dev_table

OUT = RESULTS / "paper"
NF = 64                                     # frequency grid for the averaged spectra (cycles / beat, 0..0.5)


def ma(x, k=9):
    w = np.ones(k)
    return np.convolve(x, w, "same") / np.convolve(np.ones_like(x), w, "same")


def acf(x, lag):
    x = x - x.mean()
    return float(np.dot(x[:-lag], x[lag:]) / np.dot(x, x))


def window_stats(tE_ms, tP_ms):
    IE, IP = np.diff(tE_ms), np.diff(tP_ms)
    d = tP_ms - tE_ms
    d = d - np.median(d)
    fast = d - ma(d)
    e, ef = np.diff(d), np.diff(fast)
    s2 = np.diff(d, 2)
    rmssd_e2, rmssd_p2 = np.mean(np.diff(IE) ** 2), np.mean(np.diff(IP) ** 2)
    cross = 2 * np.mean(np.diff(IE) * s2)
    sig2 = np.var(fast)
    f = np.fft.rfftfreq(len(ef))
    P = np.abs(np.fft.rfft(ef - ef.mean())) ** 2 / len(ef)
    grid = np.linspace(0, 0.5, NF)
    return {"n": len(d), "acf1_e": acf(e, 1), "acf2_e": acf(e, 2), "acf1_efast": acf(ef, 1), "acf2_efast": acf(ef, 2),
            "rmssd_e": np.sqrt(rmssd_e2), "rmssd_p": np.sqrt(rmssd_p2), "sdnn_e": np.std(IE, ddof=1),
            "sdnn_p": np.std(IP, ddof=1), "var_s2": np.var(s2), "cross": cross, "sigma2_fast": sig2,
            "var_d": np.var(d), "ratio_s2_over_e": np.var(s2) / np.var(e),
            "rho": np.var(s2) / rmssd_e2, "corr_dIE_s2": float(np.corrcoef(np.diff(IE), s2)[0, 1]),
            "explained": (rmssd_e2 + np.var(s2)) / rmssd_p2,
            "spec": np.interp(grid, f, P / sig2)}


def strict_rows():
    t = dev_table()
    for case, g in t.groupby("case", sort=False):
        yield {"cohort": "vitaldb_strict", "group": "anesthetized", "unit": case,
               **window_stats(g.ecg_time_s.to_numpy() * 1000, g.ppg_time_s.to_numpy() * 1000)}


def wearable_rows():
    import structured_posterior as sp
    for rec, v in sp.wearable_records().items():
        s = v["seg"]
        tE, tP = s.ecg_r_idx / s.fs * 1000, s.ppg_peak_idx / s.fs * 1000
        # matched pairs may skip beats (missed detections): keep the longest gap-free run
        ok = np.r_[True, (np.abs(np.diff(tE) - np.median(np.diff(tE))) < 0.5 * np.median(np.diff(tE)))]
        brk = np.flatnonzero(~ok)
        runs = np.split(np.arange(len(tE)), brk)
        r = max(runs, key=len)
        if len(r) < 60:
            continue
        yield {"cohort": "wearable", "group": rec.split("_")[1], "unit": rec, **window_stats(tE[r], tP[r])}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(strict_rows()) + list(wearable_rows())
    spec = np.array([r.pop("spec") for r in rows])
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "theory_checks.csv", index=False)
    grid = np.linspace(0, 0.5, NF)
    sp = pd.DataFrame({"f_cycles_per_beat": grid, "white_jitter_theory": 4 * np.sin(np.pi * grid) ** 2})
    for g in d.group.unique():
        m = (d.group == g).to_numpy()
        sp[f"{g}_median"] = np.median(spec[m], axis=0)
        sp[f"{g}_q25"], sp[f"{g}_q75"] = np.quantile(spec[m], [0.25, 0.75], axis=0)
    sp.to_csv(OUT / "jitter_spectrum.csv", index=False)
    report(d)


def report(d=None):
    d = pd.read_csv(OUT / "theory_checks.csv") if d is None else d
    pd.set_option("display.width", 220, "display.float_format", "{:.3f}".format)
    cols = ["acf1_e", "acf2_e", "acf1_efast", "acf2_efast", "ratio_s2_over_e", "rho", "corr_dIE_s2", "explained",
            "rmssd_e", "rmssd_p"]
    print(d.groupby("group")[cols].median().to_string())
    print("\nn per group:", d.group.value_counts().to_dict())
    # inflation law: observed RMSSD_P / RMSSD_E vs sqrt(1 + rho)
    for g, x in d.groupby("group"):
        obs, pred = x.rmssd_p / x.rmssd_e, np.sqrt(1 + x.rho)
        r = np.corrcoef(np.log(obs), np.log(pred))[0, 1]
        print(f"{g:13s} RMSSD_P/RMSSD_E median {obs.median():.2f}  predicted sqrt(1+rho) {pred.median():.2f}  "
              f"log-log r {r:.3f}  median |log ratio| {np.median(np.abs(np.log(obs / pred))):.3f}")
    sp = pd.read_csv(OUT / "jitter_spectrum.csv")
    print(sp.iloc[::8].to_string())


if __name__ == "__main__":
    main()
