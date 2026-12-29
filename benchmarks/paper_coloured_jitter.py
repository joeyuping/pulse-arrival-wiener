#!/usr/bin/env python3
"""Supplement S6 (respiration and mechanical ventilation): where the HF excess of PRV comes from, and a coloured-jitter
filter as future work.

1. HF decomposition. I^P_n = I^E_n + dd_n with dd_n = d_n - d_{n-1}, so S_P = S_E + S_dd + 2 Re S_{E,dd}. In the HF band
   (0.15-0.40 Hz, converted to cycles per beat with the median ECG interval) the excess of PRV over HRV splits into the
   delay power S_dd and the cross term. The white part of S_dd is 4 sigma^2 sin^2(pi f), with sigma^2 from the
   0.40-0.50 cycles/beat plateau of S_dd; the rest of S_dd is coloured. Strict VitalDB cohort and the wearable data
   (pleth_2, longest run of paired beats), recordings with <= 2% implausible intervals and >= 128 intervals.
2. Ventilator bump. f_r = spectral peak (0.05-0.45 cycles/beat) of the beat-to-beat pulse amplitude (peak minus
   preceding foot of the PPG waveform). With the parameters of each recording measured from its ECG (as in Fig. 2 of the
   main text: AR(2) S_E, sigma^2 from Eq. (4)), the HRV beat train G^1/2 is computed with
       white      S_N = 4 sigma^2 sin^2(pi f)                       (PAW)
       bump       S_N + max(0, P_meas - P_model) within 0.03 of f_r
       bump+2f_r  the same also within 0.03 of 2 f_r
   and scored against the ECG: HF power and RMSSD.
3. Figure: spectra of the PPG intervals, ECG intervals, delay change and pulse amplitude of the anesthetized example.

    PPG2ECG_STRICT=... PPG2ECG_PTT=... PPG2ECG_RESULTS=results/paper PYTHONPATH="src;benchmarks" python benchmarks/paper_coloured_jitter.py [fig_dir]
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
from scipy.signal import coherence, csd, welch
from scipy.stats import wilcoxon

from ppg2ecg.detection import detect_ppg_peaks, match_ppg_to_ecg
import paper_model_figure as M

R = Path(os.environ.get("PPG2ECG_RESULTS", "results/paper"))
STRICT = Path(os.environ.get("PPG2ECG_STRICT", "data/strict_clean427"))
PTT = Path(os.environ.get("PPG2ECG_PTT", "data/pulse_transit_time_ppg"))
OUT = R / "paper" / "coloured_jitter"
FIG = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "paper" / "figures"
KW = dict(fs=1.0, nperseg=64, noverlap=32, detrend="linear")
W = 0.03
EXAMPLE = "case0320_start003600_dur0300"


def amplitude(x, pk):
    """Pulse amplitude of each beat: systolic peak minus the minimum since the previous peak."""
    a = np.array([x[pk[i]] - x[pk[i - 1]:pk[i]].min() for i in range(1, len(pk))])
    return np.r_[a[0], a]


def band_power(x, rr):
    f, s = welch(x - x.mean(), **KW)
    hf = (f >= 0.15 * rr) & (f <= 0.40 * rr)
    return s[hf].sum() * (f[1] - f[0])


def decompose(ie, ip, dd):
    rr = np.median(ie) / 1000
    f, Se = welch(ie, **KW)
    _, Sp = welch(ip, **KW)
    _, Sd = welch(dd, **KW)
    _, Sx = csd(ie, dd, **KW)
    _, C = coherence(ie, dd, **KW)
    hf, top, df = (f >= 0.15 * rr) & (f <= 0.40 * rr), f >= 0.40, f[1] - f[0]
    s2 = np.median(Sd[top] / (4 * np.sin(np.pi * f[top]) ** 2))
    o = {"hrv": Se[hf].sum() * df, "prv": Sp[hf].sum() * df, "delay": Sd[hf].sum() * df,
         "cross": 2 * np.real(Sx[hf]).sum() * df, "white": (4 * s2 * np.sin(np.pi * f) ** 2)[hf].sum() * df,
         "coherence": C[hf].mean()}
    o["excess"] = o["prv"] - o["hrv"]
    o["coloured"] = o["delay"] - o["white"]
    return o


def ventilator_bump(ie, ip, a):
    rr = np.median(ie) / 1000
    p = M.oracle_params(ie, ip)
    f, Sa = welch(a - a.mean(), **KW)
    sel = (f >= 0.05) & (f <= 0.45)
    fr = f[sel][np.argmax(Sa[sel])]
    S_E, S_N, _ = M.model_curves(p, f)
    _, Pm = welch(ip - ip.mean(), **KW)
    excess = np.maximum(0, Pm / 2 - (S_E + S_N))          # two-sided, as model_curves
    rm = lambda v: np.sqrt(np.mean(np.diff(v) ** 2))  # noqa: E731
    o = {"f_r": fr, "hf_hrv": band_power(ie, rr), "hf_err_prv": band_power(ip, rr) - band_power(ie, rr)}
    for lab, harm in (("white", ()), ("bump", (1,)), ("bump2", (1, 2))):
        near = np.zeros_like(f, bool)
        for h in harm:
            near |= np.abs(f - h * fr) <= W
        bump = np.where(near, excess, 0.0)

        def G(ff, bump=bump):
            se, sn, _ = M.model_curves(p, ff)
            return se / (se + sn + np.interp(ff, f, bump))

        c = ip - ip.mean()
        m = len(c)
        pad = np.concatenate([c[::-1], c, c[::-1]])
        y = np.fft.irfft(np.fft.rfft(pad) * np.sqrt(G(np.fft.rfftfreq(3 * m))), 3 * m)[m:2 * m] + ip.mean()
        o[f"hf_err_{lab}"] = band_power(y, rr) - o["hf_hrv"]
        o[f"rmssd_err_{lab}"] = rm(y) - rm(ie)
    return o


def clean(ie, ip, dd):
    m = np.median(ie)
    bad = (ip > 1.6 * m) | (ip < 0.5 * m) | (ie > 1.6 * m) | (ie < 0.5 * m)
    if bad.mean() > 0.02 or len(ie) < 128:
        return None
    for x in (ie, ip, dd):
        x[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), x[~bad])
    return ie, ip, dd


def recordings():
    """(set, name, ECG sample idx, PPG sample idx, fs, PPG waveform with systolic peaks as maxima)."""
    for fn in sorted(STRICT.glob("case*.npz")):
        z = np.load(fn)
        yield "vitaldb", fn.stem, z["ecg_r_idx"].astype(int), z["ppg_peak_idx"].astype(int), float(z["fs"]), \
            z["ppg"].astype(float)
    for act in ("sit", "walk", "run"):
        for rec in [ln.strip() for ln in open(PTT / "RECORDS") if ln.strip().endswith("_" + act)]:
            r = wfdb.rdrecord(str(PTT / rec))
            fs = float(r.fs)
            x = r.p_signal[:, r.sig_name.index("pleth_2")]
            Rp = np.asarray(wfdb.rdann(str(PTT / rec), "atr").sample, int)
            pr = match_ppg_to_ecg(Rp, detect_ppg_peaks(x, fs, polarity="inverted"), fs)
            e, p = pr[:, 0], pr[:, 1]
            br = np.flatnonzero((np.diff(e) > 1.6 * np.median(np.diff(e))) | (np.diff(p) > 1.6 * np.median(np.diff(p))))
            cuts = np.r_[0, br + 1, len(e)]
            lo, hi = max(zip(cuts[:-1], cuts[1:]), key=lambda t: t[1] - t[0])
            yield "wearable_" + act, rec, e[lo:hi].astype(int), p[lo:hi].astype(int), fs, -x


def figure(fig_dir):
    z = np.load(STRICT / f"{EXAMPLE}.npz")
    fs = float(z["fs"])
    te, tp = z["ecg_r_idx"] / fs, z["ppg_peak_idx"] / fs
    ie, ip = np.diff(te) * 1000, np.diff(tp) * 1000
    dd = np.diff((tp - te) * 1000)
    a = amplitude(z["ppg"].astype(float), z["ppg_peak_idx"].astype(int))[1:]
    f, Sa = welch(a - a.mean(), **KW)
    sel = (f >= 0.05) & (f <= 0.45)
    fr = f[sel][np.argmax(Sa[sel])]
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": M.GRID, "grid.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    for h in (1, 2):
        ax.axvline(h * fr, color=M.INK2, ls=":", lw=0.8)
    series = ((ip, "PPG intervals", M.C_PPG, 1.0), (ie, "ECG intervals", M.C_ECG, 1.4),
              (dd, "delay change $d_n-d_{n-1}$", M.C_JIT, 1.0),
              ((a - a.mean()) / a.std() * dd.std(), "pulse amplitude (scaled)", M.C_TRAIN, 1.0))
    for x, lab, c, lw in series:
        f, s = welch(x - x.mean(), **KW)
        ax.semilogy(f[1:], s[1:] / 2, color=c, lw=lw, label=lab)
    ax.text(fr, ax.get_ylim()[1], " $f_r$", va="top", fontsize=6, color=M.INK2)
    ax.text(2 * fr, ax.get_ylim()[1], " $2f_r$", va="top", fontsize=6, color=M.INK2)
    ax.set_xlim(0, 0.5)
    ax.set_xlabel("cycles per beat")
    ax.set_ylabel("spectrum (ms$^2$ per cycle/beat)")
    ax.legend(fontsize=6, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "ventilator_jitter.pdf")
    print(f"example: HR {60000 / ie.mean():.0f} bpm, f_r {fr:.3f} cycles/beat = {fr * 60000 / ie.mean():.1f} /min")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dec, vb = [], []
    for st, name, r, pk, fs, x in recordings():
        te, tp = r / fs, pk / fs
        ie, ip = np.diff(te) * 1000, np.diff(tp) * 1000
        dd = np.diff((tp - te) * 1000)
        c = clean(ie.copy(), ip.copy(), dd.copy())
        if c is not None:
            dec.append({"set": st, "name": name, **decompose(*c)})
        if st in ("vitaldb", "wearable_sit") and len(ie) >= 200:
            vb.append({"set": st, "name": name, **ventilator_bump(ie, ip, amplitude(x, pk)[1:])})
    dec, vb = pd.DataFrame(dec), pd.DataFrame(vb)
    dec.to_csv(OUT / "hf_decomposition.csv", index=False)
    vb.to_csv(OUT / "ventilator_bump.csv", index=False)
    pd.set_option("display.width", 200)

    g = dec.groupby("set", sort=False)
    t = g[["hrv", "excess", "white", "coloured", "cross", "coherence"]].median()
    t["n"] = g.size()
    t["frac_prv_gt_hrv"] = g.apply(lambda d: (d.excess > 0).mean())
    t["frac_beyond_white"] = g.apply(lambda d: (d.excess - d.white > 0).mean())
    t["beyond_white_rel_median"] = g.apply(lambda d: ((d.excess - d.white) / d.hrv).median())
    t["beyond_white_rel_q25"] = g.apply(lambda d: ((d.excess - d.white) / d.hrv).quantile(.25))
    t["beyond_white_rel_q75"] = g.apply(lambda d: ((d.excess - d.white) / d.hrv).quantile(.75))
    t["frac_cross_neg"] = g.apply(lambda d: (d.cross < 0).mean())
    print("HF decomposition (medians in ms^2):\n", t.round(2).T.to_string())
    t.to_csv(OUT / "hf_decomposition_summary.csv")

    for st, d in vb.groupby("set", sort=False):
        print(f"\n{st} (n={len(d)}): median f_r {d.f_r.median():.3f} cycles/beat")
        for lab in ("white", "bump", "bump2"):
            e = d[f"hf_err_{lab}"]
            s = f"  {lab:6s} HF bias {np.median(e / d.hf_hrv):+.2f} x HRV, |HF err| {e.abs().median():.2f} ms^2, " \
                f"|RMSSD err| {d[f'rmssd_err_{lab}'].abs().median():.2f} ms"
            if lab != "white":
                s += f"  (p vs white: HF {wilcoxon(e.abs(), d.hf_err_white.abs()).pvalue:.1e}, " \
                     f"RMSSD {wilcoxon(d[f'rmssd_err_{lab}'].abs(), d.rmssd_err_white.abs()).pvalue:.1e})"
            print(s)
    ex = vb[vb.name == EXAMPLE].iloc[0]
    print(f"\nexample {EXAMPLE}: HF err white {ex.hf_err_white:.2f}, bump {ex.hf_err_bump:.2f}, "
          f"bump2 {ex.hf_err_bump2:.2f} (HRV HF {ex.hf_hrv:.2f} ms^2)")
    figure(FIG)


if __name__ == "__main__":
    main()
