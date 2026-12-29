#!/usr/bin/env python3
"""Fig. 2 (motivating observation): what the fluctuation of a PPG interval follows.

Identity: I^P_n = I^E_n + (d_n - d_{n-1}), d_n = PPG-ECG delay of beat n minus its window median. For every strict
VitalDB window and every sitting wearable recording (longest run of paired beats), the PPG intervals and the ECG
intervals are high-passed (minus an 11-beat centred mean) and correlated with d_n - d_{n-1} and with the ECG
intervals. Writes paper/motivation.csv and the figure with one typical example of each population.

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper python benchmarks/paper_motivation.py [fig_dir]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb

from ppg2ecg.dataset import load_cohort
from ppg2ecg.detection import detect_ppg_peaks, match_ppg_to_ecg

R = Path(os.environ.get("PPG2ECG_RESULTS", "results/paper"))
STRICT = Path(os.environ.get("PPG2ECG_STRICT", "data/strict_clean427"))
PTT = Path(os.environ.get("PPG2ECG_PTT", "data/pulse_transit_time_ppg"))
FIG = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "paper" / "figures"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C_PPG, C_JIT, C_ECG = INK, "#eb6834", "#2a78d6"
plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def hp(x, k=11):
    return x - pd.Series(x).rolling(k, center=True, min_periods=3).mean().to_numpy()


def series(te, tp):
    d = (tp - te) * 1000
    d -= np.median(d)
    ip, ie = np.diff(tp) * 1000, np.diff(te) * 1000
    gap = (ip > 1.6 * np.median(ip)) | (ip < 0.5 * np.median(ip))
    return {"ppg": hp(ip), "ecg": hp(ie), "jit": np.diff(d), "gap": gap, "ip": ip, "ie": ie}


def stats(s):
    ok = np.isfinite(s["ppg"]) & np.isfinite(s["ecg"]) & ~s["gap"]
    r = lambda a, b: float(np.corrcoef(a[ok], b[ok])[0, 1])  # noqa: E731
    rmssd = lambda x: np.sqrt(np.mean(np.diff(x[~s["gap"]]) ** 2))  # noqa: E731
    return {"r_jitter": r(s["ppg"], s["jit"]), "r_ecg": r(s["ppg"], s["ecg"]),
            "rho": rmssd(s["ip"]) ** 2 / rmssd(s["ie"]) ** 2 - 1, "gap_frac": float(s["gap"].mean())}


def collect():
    rows, ser = [], {}
    for seg in load_cohort(STRICT):
        s = series(seg.ecg_times_s, seg.ppg_times_s)
        if s["gap"].mean() > 0.02:
            continue
        ser[seg.name] = s
        rows.append({"set": "vitaldb", "name": seg.name, **stats(s)})
    for rec in [ln.strip() for ln in open(PTT / "RECORDS") if ln.strip().endswith("_sit")]:
        r = wfdb.rdrecord(str(PTT / rec))
        fs = float(r.fs)
        Rp = np.asarray(wfdb.rdann(str(PTT / rec), "atr").sample, int)
        pr = match_ppg_to_ecg(Rp, detect_ppg_peaks(r.p_signal[:, r.sig_name.index("pleth_2")], fs, polarity="inverted"), fs)
        e, p = pr[:, 0], pr[:, 1]
        br = np.flatnonzero((np.diff(e) > 1.6 * np.median(np.diff(e))) | (np.diff(p) > 1.6 * np.median(np.diff(p))))
        cuts = np.r_[0, br + 1, len(e)]
        lo, hi = max(zip(cuts[:-1], cuts[1:]), key=lambda t: t[1] - t[0])
        s = series(e[lo:hi] / fs, p[lo:hi] / fs)
        ser[rec] = s
        rows.append({"set": "wearable_sit", "name": rec, **stats(s)})
    return pd.DataFrame(rows), ser


L = 45


def shown_stretch(s, r_target=None):
    """Start of the L-beat stretch shown: no gap, no excursion beyond 5 robust SDs, the largest spread, and (VitalDB)
    a within-stretch r(PPG, jitter) at least the population median, so the example is typical, not cherry-picked."""
    x, j = s["ppg"], s["jit"]
    mad = 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x)))
    best, n_best = -1.0, 0
    for n0 in range(5, len(x) - L - 5):
        w, wj = x[n0:n0 + L], j[n0:n0 + L]
        if s["gap"][n0:n0 + L].any() or not np.isfinite(w).all() or np.nanmax(np.abs(w)) > 5 * mad:
            continue
        if r_target is not None and np.corrcoef(w, wj)[0, 1] < r_target:
            continue
        if np.std(w) > best:
            best, n_best = np.std(w), n0
    return n_best


def main():
    d, ser = collect()
    (R / "paper").mkdir(parents=True, exist_ok=True)
    d.to_csv(R / "paper" / "motivation.csv", index=False)
    print(d.groupby("set")[["r_jitter", "r_ecg", "rho"]].median().round(2).to_string())
    print(d.groupby("set")[["r_jitter", "r_ecg"]].quantile([.25, .75]).round(2).to_string())
    # typical example of each population: closest to the population medians of both correlations
    ex = {}
    for st in ("vitaldb", "wearable_sit"):
        g = d[d.set == st]
        m = g[["r_jitter", "r_ecg"]].median()
        ex[st] = g.loc[((g.r_jitter - m.r_jitter) ** 2 + (g.r_ecg - m.r_ecg) ** 2).idxmin()]
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(2, 1, figsize=(3.5, 2.75), sharex=True)          # single IEEE column
    titles = {"vitaldb": "(a) Anesthetized (VitalDB)", "wearable_sit": "(b) Healthy, sitting (wearable)"}
    for a, st in zip(ax, ("vitaldb", "wearable_sit")):
        s = ser[ex[st]["name"]]
        n0 = shown_stretch(s, d[d.set == st].r_jitter.median() if st == "vitaldb" else None)
        k = np.arange(n0, n0 + L)
        a.plot(k - n0, s["ppg"][k], color=C_PPG, lw=1.4, label=r"PPG $I^P_n$")
        a.plot(k - n0, s["jit"][k], color=C_JIT, lw=1.1, label=r"jitter difference $d_n - d_{n-1}$")
        a.plot(k - n0, s["ecg"][k], color=C_ECG, lw=1.1, label=r"ECG $I^E_n$")
        a.set_title(titles[st], loc="left", fontsize=7)
        a.set_title("r(PPG, jitter) = %.2f\nr(PPG, ECG) = %.2f, $\\rho$ = %.1f"
                    % (ex[st].r_jitter, ex[st].r_ecg, ex[st].rho), loc="right", fontsize=5.8, color=INK2,
                    linespacing=1.0)
        a.set_ylabel("ms")
    ax[1].set_xlabel("Beat")
    ax[0].legend(fontsize=6.2, ncol=3, loc="lower left", bbox_to_anchor=(-0.02, 1.25), handlelength=1.4,
                 columnspacing=0.8, handletextpad=0.4)
    fig.tight_layout(h_pad=0.6)
    fig.savefig(FIG / "motivation.pdf")
    print("examples:", {k: v["name"] for k, v in ex.items()})


if __name__ == "__main__":
    main()
