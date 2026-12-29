#!/usr/bin/env python3
"""Alternative Methods figures for the model and the filter (drafts).

hybrid      top: one anesthetized recording in time (ECG, PRV, MMSE intervals, HRV beat train, RMSSD of each);
            bottom: for both recordings of Fig. 1 the share of each frequency's PPG power that is true variability
            (= G) and jitter (1 - G), with G^1/2; and the measured output spectra of the anesthetized recording.
storyboard  synthetic: (a) beat timeline, jitter shifts the PPG beats; (b) the jitter enters the intervals
            differenced; (c) spectra: flat jitter -> rising interval noise, plus the rhythm; (d) gains G and G^1/2.

Filter parameters of the real recordings are measured from their ECG (paper_model_figure.oracle_params).

    PYTHONPATH="src;benchmarks" python benchmarks/paper_model_figure_alt.py [fig_dir]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paper_model_figure import (C_ECG, C_JIT, C_MMSE, C_PPG, C_TRAIN, EXAMPLES, FIG, INK, apply_gain, beats,
                                model_curves, oracle_params, spec)

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else FIG


def rmssd(x):
    return float(np.sqrt(np.mean(np.diff(x) ** 2)))


def hybrid():
    fig = plt.figure(figsize=(7.0, 6.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.75, wspace=0.42)
    # --- top: time domain, anesthetized patient
    te, tp = beats(EXAMPLES[0][0])
    ie, ip = np.diff(te) * 1000, np.diff(tp) * 1000
    p = oracle_params(ie, ip)
    mm, tr = apply_gain(ip, p, 1.0), apply_gain(ip, p, 0.5)
    n0, L = 120, 40
    k = np.arange(L)
    a = fig.add_subplot(gs[0, :])
    ser = [("PPG intervals (PRV)", ip, C_PPG, 1.0, "-"), ("ECG intervals (truth)", ie, C_ECG, 2.0, "-"),
           ("MMSE intervals", mm, C_MMSE, 1.4, "--"), ("HRV beat train", tr, C_TRAIN, 1.6, "-")]
    for lab, x, c, lw, ls in ser:
        seg = x[n0:n0 + L]
        a.plot(k, seg - seg.mean(), color=c, lw=lw, ls=ls, label=f"{lab}: RMSSD {rmssd(x):.1f} ms")
    a.set_xlabel("Beat")
    a.set_ylabel("Interval, centred (ms)")
    a.set_title("(a) Anesthetized patient: PRV too rough, MMSE beats too smooth, HRV beat train as rough as the ECG",
                loc="left", fontsize=8.5)
    a.legend(fontsize=6.6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.20), handlelength=2.0)
    # --- bottom: share of the power that is true variability
    f = np.linspace(0.002, 0.5, 400)
    for col, (name, label) in enumerate(EXAMPLES):
        te, tp = beats(name)
        ie, ip = np.diff(te) * 1000, np.diff(tp) * 1000
        p = oracle_params(ie, ip)
        S_E, S_N, G = model_curves(p, f)
        a = fig.add_subplot(gs[1, col])
        a.fill_between(f, 0, G, color=C_ECG, alpha=0.30, lw=0, label="true variability (share $G$)")
        a.fill_between(f, G, 1, color=C_JIT, alpha=0.30, lw=0, label="jitter (share $1-G$)")
        a.plot(f, G, color=C_MMSE, lw=1.6, label=r"MMSE: amplitude $\times G$, power $\times G^2$")
        a.plot(f, np.sqrt(G), color=C_TRAIN, lw=1.8, label=r"beat train: amplitude $\times G^{1/2}$, power $\times G$")
        a.set_xlim(0, 0.5)
        a.set_ylim(0, 1.0)
        a.set_xticks([0, 0.25, 0.5])
        a.set_xlabel("Frequency (cycles per beat)")
        a.set_title(f"({'bc'[col]}) {label}, " + rf"$\rho$ = {p['rho']:.1f}", loc="left", fontsize=8.5)
        a.grid(False)
        if col == 0:
            a.set_ylabel("Share of the PPG power")
            h0, l0 = a.get_legend_handles_labels()
    # --- bottom right: measured spectra, anesthetized
    te, tp = beats(EXAMPLES[0][0])
    ie, ip = np.diff(te) * 1000, np.diff(tp) * 1000
    p = oracle_params(ie, ip)
    a = fig.add_subplot(gs[1, 2])
    for x, c, lw, ls in ((ip, C_PPG, 1.0, "-"), (ie, C_ECG, 2.0, "-"), (apply_gain(ip, p, 1.0), C_MMSE, 1.3, "--"),
                         (apply_gain(ip, p, 0.5), C_TRAIN, 1.5, "-")):
        ff, s = spec(x)
        a.semilogy(ff, s, color=c, lw=lw, ls=ls)
    a.set_xlim(0, 0.5)
    a.set_xticks([0, 0.25, 0.5])
    a.set_xlabel("Frequency (cycles per beat)")
    a.set_ylabel(r"Power (ms$^2$ per cycle/beat)")
    a.set_title("(d) Spectra (lines as in a)", loc="left", fontsize=8.5)
    fig.legend(h0, l0, fontsize=6.6, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.0), handlelength=2.0)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.17)
    fig.savefig(OUT / "model_hybrid.pdf")
    fig.savefig(OUT / "model_hybrid.png", dpi=150)


def storyboard():
    rng = np.random.default_rng(7)
    n = 4096
    # toy rhythm: AR(2) with a respiratory resonance at 0.22 cycles/beat, mean interval 800 ms
    f0, r = 0.22, 0.80
    a1, a2 = 2 * r * np.cos(2 * np.pi * f0), -r ** 2
    x = np.zeros(n)
    for i in range(2, n):
        x[i] = a1 * x[i - 1] + a2 * x[i - 2] + rng.normal(0, 6.0)
    sigma = 6.0
    d = rng.normal(0, sigma, n + 1)
    tE = np.concatenate([[0], np.cumsum(800 + x)])
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 6.0))
    # (a) timeline
    a = ax[0, 0]
    s0, m = 200, 6
    ex = 12.0                                         # jitter drawn exaggerated so that it is visible
    tPx = tE + ex * d - tE[s0]
    for i in range(s0, s0 + m):
        a.plot([tE[i] - tE[s0]] * 2, [0.55, 0.95], color=C_ECG, lw=2)
        a.plot([tPx[i]] * 2, [0.05, 0.45], color=C_PPG, lw=2)
        a.annotate("", xy=(tPx[i], 0.47), xytext=(tE[i] - tE[s0], 0.53),
                   arrowprops=dict(arrowstyle="-|>", color=C_JIT, lw=1.0, mutation_scale=7))
    a.text(-150, 0.75, "ECG beats $t^E_n$", ha="right", va="center", fontsize=7, color=C_ECG)
    a.text(-150, 0.25, "PPG beats $t^P_n$\n(shifted by $d_n$,\nexaggerated)", ha="right", va="center", fontsize=7,
           color=C_PPG)
    i = s0 + 2
    for y, t0, t1, c, lab in ((1.02, tE[i] - tE[s0], tE[i + 1] - tE[s0], C_ECG, "$I^E_n$"),
                              (-0.02, tPx[i], tPx[i + 1], C_PPG, "$I^P_n$")):
        a.annotate("", xy=(t1, y), xytext=(t0, y), arrowprops=dict(arrowstyle="<->", color=c, lw=0.9))
        a.text((t0 + t1) / 2, y + (0.06 if y > 0.5 else -0.1), lab, ha="center", fontsize=7, color=c)
    a.set_xlim(-1500, (m - 0.6) * 800)
    a.set_ylim(-0.2, 1.2)
    a.axis("off")
    a.set_title(r"(a) Each pulse arrives with a random delay $d_n$", loc="left", fontsize=8.5)
    a.text(0.5, -0.12, r"$I^P_n = I^E_n + d_n - d_{n-1}$", transform=a.transAxes, ha="center", fontsize=8.5)
    # (b) jitter in times vs in intervals
    a = ax[0, 1]
    k = np.arange(30)
    a.plot(k, d[300:330], color=C_JIT, lw=1.0, marker="o", ms=2.5, label=r"delay $d_n$ (white)")
    a.plot(k, np.diff(d)[300:330], color=INK, lw=1.3, label=r"in the interval: $d_n - d_{n-1}$")
    a.set_xlabel("Beat")
    a.set_ylabel("ms")
    a.legend(fontsize=6.6, loc="lower center", ncol=2, handlelength=1.6)
    a.set_ylim(-4.8 * sigma, 3.2 * sigma)
    a.set_title("(b) Differencing turns the delay into a zigzag", loc="left", fontsize=8.5)
    # (c) spectra
    a = ax[1, 0]
    f = np.linspace(0.002, 0.5, 400)
    z = np.exp(-2j * np.pi * f)
    S_E = 36.0 / np.abs(1 - a1 * z - a2 * z ** 2) ** 2
    S_N = 4 * sigma ** 2 * np.sin(np.pi * f) ** 2
    a.plot(f, np.full_like(f, sigma ** 2), color=C_JIT, lw=1.0, ls=":", label=r"delay: flat, $\sigma^2$")
    a.plot(f, S_N, color=C_JIT, lw=1.8, ls="--", label=r"jitter in intervals: $4\sigma^2\sin^2(\pi f)$")
    a.plot(f, S_E, color=C_ECG, lw=1.8, label=r"true rhythm $S_E$ (breathing peak)")
    a.plot(f, S_E + S_N, color=INK, lw=1.4, label=r"PPG intervals $P = S_E + S_N$")
    a.set_yscale("log")
    a.set_ylim(5, 3e3)
    a.set_xlim(0, 0.5)
    a.set_xlabel("Frequency (cycles per beat)")
    a.set_ylabel(r"Power (ms$^2$ per cycle/beat)")
    a.legend(fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    a.set_title("(c) The jitter adds power that grows with frequency", loc="left", fontsize=8.5)
    # (d) gains and resulting power
    a = ax[1, 1]
    G = S_E / (S_E + S_N)
    a.fill_between(f, 0, G, color=C_ECG, alpha=0.25, lw=0)
    a.fill_between(f, G, 1, color=C_JIT, alpha=0.25, lw=0)
    a.plot(f, G, color=C_MMSE, lw=1.6, label=r"MMSE: amplitude $\times G$ (power $\times G^2$: too little)")
    a.plot(f, np.sqrt(G), color=C_TRAIN, lw=1.8, label=r"beat train: amplitude $\times G^{1/2}$ (power $\times G$)")
    a.text(0.40, 0.08, "jitter share", fontsize=7, color=C_JIT, ha="center")
    a.text(0.07, 0.45, "true share\n$G = S_E/P$", fontsize=7, color=C_ECG, ha="center")
    a.set_xlim(0, 0.5)
    a.set_ylim(0, 1.0)
    a.set_xlabel("Frequency (cycles per beat)")
    a.set_ylabel("Share of PPG power / gain")
    a.legend(fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    a.grid(False)
    a.set_title("(d) Keep the true share of the power", loc="left", fontsize=8.5)
    fig.tight_layout(h_pad=1.2)
    fig.savefig(OUT / "model_storyboard.pdf")
    fig.savefig(OUT / "model_storyboard.png", dpi=150)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    hybrid()
    storyboard()
