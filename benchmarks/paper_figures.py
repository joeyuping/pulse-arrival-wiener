#!/usr/bin/env python3
"""Figures of the journal paper (theory filter as the main method), from saved results only.

    PPG2ECG_RESULTS=results/paper PYTHONPATH="src;benchmarks" python benchmarks/paper_figures.py <out_dir>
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

R = Path(os.environ.get("PPG2ECG_RESULTS", "results/paper"))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "paper" / "figures"
GROUPS = [("anesthetized", "anesthetized"), ("sit", "sitting"), ("walk", "walking"), ("run", "running")]
COL = {"anesthetized": "#2a78d6", "sit": "#eb6834", "walk": "#1baf7a", "run": "#eda100"}
MRK = {"anesthetized": "o", "sit": "s", "walk": "^", "run": "D"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def theory_test():
    sp = pd.read_csv(R / "paper" / "jitter_spectrum.csv")
    ck = pd.read_csv(R / "paper" / "theory_checks.csv")
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.95))                    # single IEEE column
    f = sp.f_cycles_per_beat
    ax[0].plot(f, sp.white_jitter_theory, color=INK, lw=1.6, ls="--", label=r"white: $4\sin^2(\pi f)$")
    for g, lab in GROUPS:
        y = np.convolve(sp[f"{g}_median"], np.ones(5) / 5, "same")      # 5-bin smoothing for display
        ax[0].plot(f[2:-2], y[2:-2], color=COL[g], lw=1.4, label=lab)
    ax[0].set_xlabel("cycles per beat")
    ax[0].set_ylabel(r"spectrum of $d_n-d_{n-1}$ / $\sigma^2$")
    ax[0].set_xticks([0, 0.25, 0.5]); ax[0].set_xticklabels(["0", "0.25", "0.5"])
    ax[0].set_title("(a) Jitter spectrum", loc="left", fontsize=7)
    lo, hi = 0.9, 12
    ax[1].plot([lo, hi], [lo, hi], color=INK, lw=1, ls="--")
    for g, lab in GROUPS:
        x = ck[ck.group == g]
        ax[1].scatter(np.sqrt(1 + x.rho), x.rmssd_p / x.rmssd_e, s=14 if g != "anesthetized" else 8,
                      marker=MRK[g], color=COL[g], edgecolor="#fcfcfb", linewidth=0.4, alpha=0.85, label=lab)
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlim(lo, hi); ax[1].set_ylim(lo, hi)
    ticks = [1, 2, 4, 8]
    for a in (ax[1].xaxis, ax[1].yaxis):
        a.set_ticks(ticks); a.set_ticklabels([str(t) for t in ticks]); a.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[1].set_xlabel(r"predicted $\sqrt{1+\rho}$")
    ax[1].set_ylabel(r"RMSSD$_{\mathrm{PPG}}$ / RMSSD$_{\mathrm{ECG}}$")
    ax[1].set_title("(b) RMSSD inflation", loc="left", fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.8)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=6.2, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.0), handlelength=1.4,
               columnspacing=0.8, handletextpad=0.4)
    fig.savefig(OUT / "theory_test.pdf")


def posterior():
    a = pd.read_csv(R / "strict_eval" / "by_case.csv")
    a = a[a.model == "calibrated"].drop_duplicates(["case", "stage"])
    t = pd.read_csv(R / "paper" / "strict_theory_by_case.csv")
    series = [("Uncorrected", a[a.stage == "raw_ppg"]), ("Median-3", a[a.stage == "adaptive_median3_only"]),
              ("PAW beat times", t[t.stage == "learned_corrected_then_clean"]),
              ("PAW beat train", t[t.stage == "learned_posterior"])]
    cols = ["#b4b2a9", "#8a8880", "#86b6ef", "#2a78d6"]
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.65))                    # single IEEE column
    for k, (m, lab) in enumerate([("err_rmssd_ms", "signed error (ms)"), ("err_lf_hf_ratio", "signed error")]):
        data = [s[m].dropna().to_numpy() for _, s in series]
        bp = ax[k].boxplot(data, vert=False, whis=(5, 95), showfliers=False, widths=0.6, patch_artist=True,
                           medianprops={"color": INK, "lw": 1.5})
        for p, c in zip(bp["boxes"], cols):
            p.set_facecolor(c); p.set_edgecolor("#fcfcfb")
        ax[k].axvline(0, color=INK, lw=1)
        ax[k].set_yticks(range(1, 5)); ax[k].set_yticklabels([lab for lab, _ in series] if k == 0 else [])
        ax[k].set_xlabel(lab)
        ax[k].invert_yaxis()
    ax[0].set_xscale("symlog", linthresh=2); ax[1].set_xscale("symlog", linthresh=1)
    for a, tk in ((ax[0], [-10, -2, 0, 2, 10, 30]), (ax[1], [-10, -1, 0, 1, 10])):
        a.tick_params(axis="x", labelsize=6)
        a.set_xticks(tk); a.set_xticklabels([str(v) for v in tk]); a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[0].set_title("(a) RMSSD", loc="left", fontsize=7)
    ax[1].set_title("(b) LF/HF ratio", loc="left", fontsize=7)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(OUT / "posterior_bias.pdf")


def wearable():
    w = pd.read_csv(R / "wearable_loso" / "by_record.csv")
    sp = pd.read_csv(R / "structured_posterior" / "wearable_by_record.csv")
    sp = sp[(sp.input == "pleth2") & (sp.hrv_from == "posterior")]
    series = [("Uncorrected (cleaned)", w[w.stage == "clean_only"], "#8a8880"),
              ("PAW, VitalDB-trained", sp[sp.setting == "vitaldb"], "#eb6834"),
              ("PAW, wearable-trained (LOSO)", sp[sp.setting == "wearable"], "#2a78d6")]
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    acts = ["sit", "walk", "run"]
    rng = np.random.default_rng(0)
    for j, (lab, d, c) in enumerate(series):
        d = d.assign(activity=d.record.str.split("_").str[1])
        for i, act in enumerate(acts):
            v = d[d.activity == act].err_rmssd_ms.dropna().to_numpy()
            x = i + (j - (len(series) - 1) / 2) * 0.25
            ax.scatter(x + rng.uniform(-0.05, 0.05, len(v)), v, s=9, color=c, edgecolor="#fcfcfb", linewidth=0.3,
                       label=lab if i == 0 else None, zorder=3)
            ax.plot([x - 0.08, x + 0.08], [np.median(v)] * 2, color=INK, lw=1.6, zorder=4)
    ax.axhline(0, color=INK, lw=1)
    ax.set_yscale("symlog", linthresh=5)
    ax.set_ylim(-60, 300)
    ax.set_yticks([-50, -20, -5, 0, 5, 20, 50, 200]); ax.set_yticklabels(["-50", "-20", "-5", "0", "5", "20", "50", "200"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks(range(3)); ax.set_xticklabels(["sitting", "walking", "running"])
    ax.set_ylabel("signed RMSSD error (ms)")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=6.5, ncol=len(series), loc="lower center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "wearable.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    theory_test(); posterior(); wearable()
    print("figures in", OUT)
