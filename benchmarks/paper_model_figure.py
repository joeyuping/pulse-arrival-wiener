#!/usr/bin/env python3
"""Methods figure: the measurement model and the filter, in spectra, for the two recordings of Fig. 1.

Per recording (anesthetized patient, case0320 of the strict cohort, rho = 3.4; healthy adult sitting, s20_sit,
rho = 0.8), with the model parameters of that recording measured from its paired ECG (an illustration of the
derivation; PAW estimates them from the PPG alone): AR(2) of the ECG intervals by Yule-Walker (a1, a2, q) and the
jitter variance from Eq. (4), sigma^2 = (RMSSD_P^2 - RMSSD_E^2) / 6.
    (a) model: S_E (AR(2)), S_N = 4 sigma^2 sin^2(pi f) and P = S_E + S_N, over the measured spectra of the PPG and
        ECG intervals (Welch, 64-beat Hann segments, in cycles per beat)
    (b) the gains G (MMSE) and G^1/2 (HRV beat train)
    (c) measured spectra of the PPG intervals passed through G and G^1/2, against the ECG and the uncorrected PPG
Spectra are two-sided densities in ms^2 per (cycle/beat), the normalisation of ppg2ecg.theory (var = int_-1/2^1/2 S).

    PYTHONPATH="src;benchmarks" PPG2ECG_RESULTS=results/paper python benchmarks/paper_model_figure.py [fig_dir]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wfdb
from scipy.signal import welch

from ppg2ecg.dataset import load_cohort
from ppg2ecg.detection import detect_ppg_peaks, match_ppg_to_ecg

ROOT = Path(__file__).resolve().parents[1]
R = Path(os.environ.get("PPG2ECG_RESULTS", "results/paper"))
STRICT = Path(os.environ.get("PPG2ECG_STRICT", "data/strict_clean427"))
PTT = Path(os.environ.get("PPG2ECG_PTT", "data/pulse_transit_time_ppg"))
FIG = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "paper" / "figures"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C_PPG, C_JIT, C_ECG, C_MMSE, C_TRAIN = INK, "#eb6834", "#2a78d6", "#8a8984", "#1baf7a"
plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
EXAMPLES = (("case0320_start003600_dur0300", "anesthetized"), ("s20_sit", "healthy, sitting"))


def beats(name):
    """(ECG times, PPG times) in s of the window used in Fig. 1."""
    if name.startswith("case"):
        seg = next(s for s in load_cohort(STRICT) if s.name == name)
        return np.asarray(seg.ecg_times_s, float), np.asarray(seg.ppg_times_s, float)
    r = wfdb.rdrecord(str(PTT / name))
    fs = float(r.fs)
    Rp = np.asarray(wfdb.rdann(str(PTT / name), "atr").sample, int)
    pr = match_ppg_to_ecg(Rp, detect_ppg_peaks(r.p_signal[:, r.sig_name.index("pleth_2")], fs, polarity="inverted"), fs)
    e, p = pr[:, 0], pr[:, 1]
    br = np.flatnonzero((np.diff(e) > 1.6 * np.median(np.diff(e))) | (np.diff(p) > 1.6 * np.median(np.diff(p))))
    cuts = np.r_[0, br + 1, len(e)]
    lo, hi = max(zip(cuts[:-1], cuts[1:]), key=lambda t: t[1] - t[0])
    return e[lo:hi] / fs, p[lo:hi] / fs


def spec(x):
    """Welch estimate of the two-sided density (cycles per beat) of a centred interval series."""
    f, s = welch(np.asarray(x, float) - np.mean(x), fs=1.0, nperseg=64, noverlap=32, detrend="linear")
    return f[1:], s[1:] / 2


def oracle_params(ie, ip):
    """AR(2) of the centred ECG intervals (Yule-Walker) and sigma^2 from the RMSSD inflation, Eq. (4)."""
    x = ie - ie.mean()
    n = len(x)
    r = np.array([np.dot(x[: n - k], x[k:]) / n for k in range(3)])
    a1, a2 = np.linalg.solve([[r[0], r[1]], [r[1], r[0]]], r[1:])
    q = r[0] - a1 * r[1] - a2 * r[2]
    rm = lambda v: np.mean(np.diff(v) ** 2)  # noqa: E731
    return {"a1": a1, "a2": a2, "q": q, "sigma2": max(rm(ip) - rm(ie), 0.0) / 6, "rho": rm(ip) / rm(ie) - 1}


def apply_gain(ip, p, gamma):
    """Centred PPG intervals through G^gamma (mirror-padded FFT, as ppg2ecg.theory.TheoryNet.forward)."""
    c = ip - ip.mean()
    m = len(c)
    pad = np.concatenate([c[::-1], c, c[::-1]])
    _, _, G = model_curves(p, np.fft.rfftfreq(3 * m))
    return np.fft.irfft(np.fft.rfft(pad) * G ** gamma, 3 * m)[m: 2 * m] + ip.mean()


def model_curves(p, f):
    a1, a2, q, s2 = p["a1"], p["a2"], p["q"], p["sigma2"]
    z = np.exp(-2j * np.pi * f)
    S_E = q / np.abs(1 - a1 * z - a2 * z ** 2) ** 2
    S_N = 4 * s2 * np.sin(np.pi * f) ** 2
    return S_E, S_N, S_E / (S_E + S_N)


def main():
    """Single IEEE column: rows (a) model, (b) gain, (c) output spectra; columns the two recordings."""
    FIG.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(3.5, 4.8))
    gs = fig.add_gridspec(6, 2, height_ratios=[0.50, 1, 0.30, 0.75, 0.36, 1], hspace=0.14, wspace=0.28,
                          left=0.13, right=0.97, top=0.995, bottom=0.075)
    ax = np.array([[fig.add_subplot(gs[r, c]) for c in range(2)] for r in (1, 3, 5)])
    leg = [fig.add_subplot(gs[r, :]) for r in (0, 2, 4)]
    fm = np.linspace(0.004, 0.5, 400)
    for col, (name, label) in enumerate(EXAMPLES):
        te, tp = beats(name)
        ie, ip = np.diff(te) * 1000, np.diff(tp) * 1000
        p = oracle_params(ie, ip)
        rho = p["rho"]
        S_E, S_N, G = model_curves(p, fm)
        mmse, train = apply_gain(ip, p, 1.0), apply_gain(ip, p, 0.5)
        f, s_ppg = spec(ip)
        _, s_ecg = spec(ie)
        _, s_mmse = spec(mmse)
        _, s_train = spec(train)

        a = ax[0, col]
        a.semilogy(f, s_ppg, color=C_PPG, lw=0.7, alpha=0.4, label="PPG, measured")
        a.semilogy(f, s_ecg, color=C_ECG, lw=0.7, alpha=0.4, label="ECG, measured")
        a.semilogy(fm, S_E + S_N, color=C_PPG, lw=1.5, label=r"$P = S_E + S_N$")
        a.semilogy(fm, S_E, color=C_ECG, lw=1.5, label=r"$S_E$: AR(2) rhythm")
        a.semilogy(fm, S_N, color=C_JIT, lw=1.5, ls="--", label=r"$S_N$: jitter")
        a.text(0.97, 0.95, f"{label}\n" + rf"$\rho$ = {rho:.1f}", transform=a.transAxes, ha="right", va="top",
               fontsize=6.2, color=INK, linespacing=1.1)

        a = ax[1, col]
        a.plot(fm, G, color=C_MMSE, lw=1.5, label=r"$G = S_E/(S_E+S_N)$: MMSE beats")
        a.plot(fm, np.sqrt(G), color=C_TRAIN, lw=1.5, label=r"$G^{1/2}$: HRV beat train")
        a.set_ylim(0, 1.05)

        a = ax[2, col]
        a.semilogy(f, s_ppg, color=C_PPG, lw=0.9, alpha=0.5, label="PPG (PRV)")
        a.semilogy(f, s_ecg, color=C_ECG, lw=1.5, label="ECG (truth)")
        a.semilogy(f, s_mmse, color=C_MMSE, lw=1.2, ls="--", label=r"MMSE beats ($G^2P$)")
        a.semilogy(f, s_train, color=C_TRAIN, lw=1.2, label=r"beat train ($G\,P$)")
        lo = min(s_ecg.min(), s_mmse.min(), s_train.min())
        hi = max(s_ppg.max(), s_ecg.max())
        for r in (0, 2):
            ax[r, col].set_ylim(lo / 2, hi * 2)
            ax[r, col].yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=4))
            ax[r, col].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        for a in ax[:, col]:
            a.set_xlim(0, 0.5)
            a.set_xticks([0, 0.25, 0.5])
            a.set_xticklabels(["0", "0.25", "0.5"] if a is ax[2, col] else [])
        print(f"{name}: a1={p['a1']:.2f} a2={p['a2']:.2f} q={p['q']:.1f} sigma2={p['sigma2']:.1f} rho={rho:.2f}",
              flush=True)
    ax[1, 1].tick_params(axis="y", labelleft=False)
    ax[0, 0].set_ylabel("spectrum")
    ax[1, 0].set_ylabel("gain")
    ax[2, 0].set_ylabel("spectrum")
    for c in range(2):
        ax[2, c].set_xlabel("cycles per beat")
    titles = ("(a) Model of the PPG intervals", "(b) Wiener gain", "(c) Spectra of the outputs")
    for r, (l, t) in enumerate(zip(leg, titles)):
        l.axis("off")
        h, lab = ax[r, 0].get_legend_handles_labels()
        lg = l.legend(h, lab, ncol=3 if r == 0 else 2, fontsize=6, loc="lower left", bbox_to_anchor=(-0.09, -0.05),
                      title=t, title_fontsize=7, alignment="left", handlelength=1.6, columnspacing=1.0,
                      handletextpad=0.4, borderaxespad=0.0, labelspacing=0.25)
    fig.savefig(FIG / "model_spectra.pdf")
    fig.savefig(FIG / "model_spectra.png", dpi=200)


if __name__ == "__main__":
    main()
