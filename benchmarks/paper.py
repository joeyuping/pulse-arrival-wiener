#!/usr/bin/env python3
"""Tables, figures and every number of the Results section from the files in results/ (no raw data needed).

    python benchmarks/paper.py [--out paper]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
INDICES = ("hr", "sdnn", "rmssd", "lf", "hf", "lfhf")
TIMES = ("pos_rms", "pos_rms_used")                             # over all beats; over the beats that HRV uses
GREY, BLUE, ORANGE, DARK = "#7A8794", "#1F5FA8", "#D9822B", "#222222"
PAW = {"paw_intervals_cv": r"\paw{}, pulse times only", "paw_window_cv": r"\paw{}, shape sets one gain", "paw_trust_cv": r"\paw{}, shape as trust cue",
       "paw_delay_cv": r"\paw{}, shape as delay cue",
       "paw_full_cv": r"\paw{}, full"}
BLACK = {"cal_surgery": "Calibrated linear, pulse times", "cnn_surgery": "CNN, pulse times", "cal_shape_surgery": "Calibrated linear, with shape",
         "cnn_shape_surgery": "CNN, with shape"}
SIZE = {"paw_intervals_cv": "28", "paw_window_cv": "76", "paw_delay_cv": "190", "paw_trust_cv": "83", "paw_full_cv": "197", "cal_surgery": "202", "cnn_surgery": "20,833",
        "cal_shape_surgery": "718", "cnn_shape_surgery": "21,793"}


def holm(p):
    p = np.asarray(p, float)
    o, q = np.argsort(p), np.empty(len(p))
    q[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return q


def paired(a, b):
    d = (a - b).dropna()
    return wilcoxon(d).pvalue if len(d) > 5 and (d != 0).any() else 1.0


class Surgery:
    def __init__(self, d):
        d = d[d.set == "surgery"]
        self.ref = d[d.model == "raw"].set_index("rec").sort_index()
        self.v = {k: d.pivot(index="rec", columns="model", values=k) for k in INDICES + ("pos_rms", "pos_rms_used")}
        for k in INDICES:
            t, m = self.ref[f"{k}_ref"], self.v[k]["median3"]
            const, recal = pd.Series(np.nan, t.index), pd.Series(np.nan, t.index)
            for f in self.ref.fold.unique():
                te = self.ref.fold == f
                tr = ~te & (t > 0) & (m > 0)
                const[te], recal[te] = t[tr].median(), np.exp(np.polyval(np.polyfit(np.log(m[tr]), np.log(t[tr]), 1), np.log(m[te])))
            self.v[k]["constant"], self.v[k]["recalibrated"] = const, recal
        self.e = {k: self.v[k].div(self.ref[f"{k}_ref"], axis=0).sub(1).abs() * 100 for k in INDICES}
        self.boot = np.random.default_rng(0).integers(0, len(self.ref), (1000, len(self.ref)))

    def ratio(self, m, k="rmssd"):
        return self.v[k][m] / self.ref[f"{k}_ref"]

    def bias(self, m, k="rmssd"):
        return 100 * (self.ratio(m, k).median() - 1)

    def within(self, m):
        return 100 * self.ratio(m).between(1 / 1.5, 1.5)

    def ci(self, x):
        x = x.reindex(self.ref.index).to_numpy()
        return np.percentile([np.nanmedian(x[i]) for i in self.boot], [2.5, 97.5])


def wearable(d, s):
    """Median RMSSD error per subject and method, with a constant from the other subjects in the same activity."""
    d = d[d.set == s]
    r = d[d.model == "raw"].set_index("rec")
    c = r.reset_index().assign(model="constant")
    c["pos_rms"] = np.nan
    c["rmssd"] = [r[(r["sub"] != x["sub"]) & (r.act == x.act)].rmssd_ref.median() for _, x in c.iterrows()]
    d = pd.concat([d, c])
    d = d.assign(b=(d.rmssd / d.rmssd_ref - 1) * 100)
    d["e"] = d.b.abs()
    return d.groupby(["sub", "model"]).e.median().unstack(), d


def bold(v, best, f):
    t = f.format(v)
    return rf"\textbf{{{t}}}" if f.format(best) == t else t


def table_accuracy(S):
    cols = {"rmssd": "{:.1f}", "bias": "{:+.0f}", "within": "{:.0f}", "sdnn": "{:.1f}", "hf": "{:.0f}", "lfhf": "{:.0f}", "pos_rms": "{:.1f}", "pos_rms_used": "{:.1f}"}

    def value(m, c):
        return S.within(m).mean() if c == "within" else S.bias(m) if c == "bias" else S.v[c][m].median() if c in TIMES else S.e[c][m].median()

    models = [*BLACK, *PAW]
    best = {c: (max if c == "within" else min)((value(m, c) for m in models), key=abs if c == "bias" else None) for c in cols}
    L = [r"\begin{tabular}{@{}lrcccccccc@{}}", r"\toprule",
         r"Method & Numbers & RMSSD & RMSSD & Within & SDNN & HF & LF/HF & \multicolumn{2}{c@{}}{Beat time (ms)} \\",
         r" & learned & error (\%) & bias (\%) & $1.5\times$ (\%) & error (\%) & error (\%) & error (\%) & all & used \\", r"\midrule"]
    for m, n in (("raw", "Uncorrected PRV"), ("constant", "Constant$^{a}$"), ("median3", "Adaptive median-3"), ("recalibrated", "Recalibrated median-3$^{b}$")):
        L.append(f"{n} & & " + " & ".join("---" if c in TIMES and m != "raw" else cols[c].format(value(m, c)) for c in cols) + r" \\")
    for group in (BLACK, PAW):
        L.append(r"\midrule")
        for m, n in group.items():
            L.append(f"{n} & {SIZE[m]} & " + " & ".join(bold(value(m, c), best[c], cols[c]) for c in cols) + r" \\")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}"]).replace("& -", "& $-$").replace("$-$--", "---")


def typical(d, same=False):
    """Typical RMSSD error (%) per subject, by method."""
    x, t = ("rmssd_same", "rmssd_same_ref") if same else ("rmssd", "rmssd_ref")
    return d.assign(e=(d[x] / d[t] - 1).abs() * 100, model=d.model.str.replace("_surgery$|_transfer$|_cv$", "", regex=True)).groupby(["sub", "model"]).e.median().unstack()


P_ROWS = {"raw": "Uncorrected PRV", "median3": "Adaptive median-3", "cnn": "CNN, pulse times", "cnn_shape": "CNN, with shape", "cal": "Calibrated linear, pulse times",
          "cal_shape": "Calibrated linear, with shape", "paw_intervals": r"\paw{}, pulse times only", "paw_full": r"\paw{}, full"}


def point_errors(d, p):
    """Dataset -> errors at the peak, at the steepest upstroke, and there over the same beats."""
    k = d.model.str.fullmatch(r"raw|median3|(cnn|cal)(_shape)?_(surgery|transfer)|paw_(intervals|full)_(cv|transfer)")
    d, p = d[k.fillna(False).astype(bool)], p[p.point == "slope"]
    d = d[(d.set == "surgery") | ~d.model.str.endswith("_surgery")]
    return {s: [typical(d[d.set == s]), typical(p[p.set == s]), typical(p[p.set == s], same=True)] for s in ("surgery", "finger clip", "wrist")}


def table_points(P):
    med = {s: [x.median() for x in v] for s, v in P.items()}
    L = [r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule", r" & \multicolumn{3}{c}{Surgery (cross-validated)} & \multicolumn{3}{c}{Finger clip} & \multicolumn{3}{c@{}}{Wrist} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}", "Method" + r" & Peak & Upstroke & same beats" * 3 + r" \\", r"\midrule"]
    names = list(P_ROWS)[2:]
    for m, n in P_ROWS.items():
        L.append((r"\midrule " if m in ("cnn", "paw_intervals") else "") + n + " & " + " & ".join(
            bold(med[s][i][m], min(med[s][i][q] for q in names), "{:.1f}") if m in names else f"{med[s][i][m]:.1f}" for s in P for i in range(3)) + r" \\")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}"])


def by_activity(p):
    y = p[(p.point == "slope") & (p.set == "finger clip")]
    return y.assign(e=(y.rmssd / y.rmssd_ref - 1).abs() * 100, model=y.model.str.replace("_transfer$", "", regex=True)).pivot_table(index="sub", columns=["act", "model"], values="e")


def table_activity(A, P):
    """Finger clip by activity at the steepest upstroke, and subjects that a correction made worse than uncorrected PRV."""
    F, W = P["finger clip"][1], P["wrist"][1]
    med = A.median()
    L = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule", r" & \multicolumn{3}{c}{Finger clip, error (\%)} & \multicolumn{2}{c@{}}{Made worse} \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-6}",
         r"Method & sit & walk & run & finger & wrist \\", r"\midrule"]
    for m, n in P_ROWS.items():
        w = ["---"] * 2 if m == "raw" else [f"{(u[m] > u['raw']).sum()}/{len(u)}" for u in (F, W)]
        L.append((r"\midrule " if m in ("cnn", "paw_intervals") else "") + n + " & " + " & ".join([bold(med[k, m], min(med[k, q] for q in P_ROWS), "{:.1f}") for k in ("sit", "walk", "run")] + w) + r" \\")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}"])


def point_numbers(S, P, d, p):
    b, a = S.e["rmssd"]["raw"], S.e["rmssd"]["paw_full_cv"]
    o = [f"\nWHO GETS WORSE with the full filter: {100 * (a > b).mean():.0f}% of patients; {100 * (a > b)[b <= 10].mean():.0f}% of the {(b <= 10).sum()} with an uncorrected error of at most 10%", "\nSTEEPEST UPSTROKE"]
    A = by_activity(p)
    for k in ("sit", "walk", "run"):
        o.append(f"  finger clip, {k} ({A[k, 'raw'].notna().sum()}): " + ", ".join(f"{m} {A[k, m].median():.1f} (p against median-3 {paired(A[k, m], A[k, 'median3']):.2g}, uncorrected {paired(A[k, m], A[k, 'raw']):.2g})" for m in P_ROWS))
    for s, v in P.items():
        for n, x in zip(("at the upstroke", "there over the same beats"), v[1:]):
            g = np.random.default_rng(0).integers(0, len(x), (2000, len(x)))
            o.append(f"  {s}, {n}: " + ", ".join("{} {:.1f} ({:.1f}-{:.1f})".format(m, x[m].median(), *np.nanpercentile(np.nanmedian(x[m].to_numpy()[g], 1), [2.5, 97.5])) for m in P_ROWS))
            o.append("    p: " + ", ".join(f"{i} against {j} {paired(x[i], x[j]):.2g}" for i, j in (("paw_full", "median3"), ("paw_intervals", "median3"), ("paw_full", "paw_intervals"), ("paw_full", "cnn_shape"))))
        o.append("    upstroke against peak, p: " + ", ".join(f"{m} {paired(v[1][m], v[0][m]):.2g}" for m in P_ROWS))
        a, b = (x[(x.set == s) & (x.model == "raw") & (x.get("point", "slope") == "slope")].groupby("sub").pos_rms.median() for x in (d, p))
        o.append(f"    beat-time error of the uncorrected PPG: peak {a.median():.1f}, upstroke {b.median():.1f} ms, p {paired(b.reindex(a.index), a):.2g}")
    return "\n".join(o)


def numbers(S, W, d) -> str:
    o, e, main = [], S.e["rmssd"], "paw_full_cv"

    def med(m, k="rmssd"):
        lo, hi = S.ci(S.e[k][m])
        return f"{S.e[k][m].median():.1f}% ({lo:.1f}-{hi:.1f})"

    o.append(f"SURGERY, {len(S.ref)} patients; medians with 95% bootstrap intervals")
    for m in ("raw", "median3", "recalibrated", "constant", *BLACK, *PAW, *(c for c in e if "|mmse" in c or "seed" in c)):
        r = np.log(S.ratio(m))
        o.append(f"  {m:26s} RMSSD error {med(m)}, bias {S.bias(m):+.1f}%, within 1.5x {S.within(m).mean():.1f}%, limits x{np.exp(r.mean() - 1.96 * r.std()):.2f} to x{np.exp(r.mean() + 1.96 * r.std()):.2f}; "
                 f"SDNN {S.e['sdnn'][m].median():.1f}% bias {S.bias(m, 'sdnn'):+.1f}; HF {S.e['hf'][m].median():.0f}% bias {S.bias(m, 'hf'):+.0f}; LF/HF {S.e['lfhf'][m].median():.0f}% bias {S.bias(m, 'lfhf'):+.0f}")
    others = [*BLACK, *(m for m in PAW if m != main), "recalibrated", "median3", "constant", "raw", main + "|mmse"]
    for k in ("rmssd", "sdnn", "hf", "lfhf"):
        o.append(f"  full PAW against others, {k}, Holm-adjusted p: " + ", ".join(f"{m} {q:.2g}" for m, q in zip(others, holm([paired(S.e[k][main], S.e[k][m]) for m in others]))))
    o.append(f"  pulse times only: PAW against calibrated p={paired(e['paw_intervals_cv'], e['cal_surgery']):.2g}, CNN p={paired(e['paw_intervals_cv'], e['cnn_surgery']):.2g}")
    s3 = [main, "paw_full_seed43_cv", "paw_full_seed44_cv"]
    if all(m in e for m in s3):
        x = np.log(pd.concat([S.v["rmssd"][m] for m in s3], axis=1))
        o.append(f"  three seeds: {', '.join(f'{e[m].median():.1f}%' for m in s3)}; spread of one patient's RMSSD between seeds, median {100 * x.std(axis=1).median():.2f}%")
    b = S.v["pos_rms"]
    o.append("  beat-time error of full PAW against others, Holm-adjusted p: " + ", ".join(f"{m} {q_:.2g}" for m, q_ in zip([*BLACK, *(m for m in PAW if m != main), "raw"], holm(
        [paired(b[main], b[m]) for m in [*BLACK, *(m for m in PAW if m != main), "raw"]]))))
    b = S.v["pos_rms_used"]
    o.append("  beat-time error over the beats used for HRV, median ms: " + ", ".join(f"{m} {b[m].median():.1f}" for m in ("raw", *BLACK, *PAW)) + "; full PAW against pulse times and raw p=" + ", ".join(
        f"{paired(b[main], b[m]):.2g}" for m in ("paw_intervals_cv", "raw")))
    steps = ["paw_intervals_cv", "paw_window_cv", "paw_trust_cv", "paw_full_cv"]
    irr = S.ref.irregular >= 0.05
    for n, k in ((f"irregular rhythm ({irr.sum()})", irr), (f"other patients ({(~irr).sum()})", ~irr)):
        o.append(f"  {n}: ECG RMSSD {S.ref.rmssd_ref[k].median():.0f} ms; " + ", ".join(f"{m} {e[m][k].median():.1f}% bias {100 * (S.ratio(m)[k].median() - 1):+.0f} within {S.within(m)[k].mean():.0f}%"
                 for m in ("raw", "median3", *BLACK, *PAW)))
        o.append("    each step against the one before, p: " + ", ".join(f"{y[4:-3]} {paired(e[y][k], e[x][k]):.2g}" for x, y in zip(steps, steps[1:])) + f"; full against raw {paired(e[main][k], e['raw'][k]):.2g}")
    q = pd.qcut(S.ref.rmssd_ref, 4)
    for m in (main, "cnn_shape_surgery"):
        o.append(f"  {m} bias by quarter of ECG RMSSD: " + ", ".join(f"{100 * (v - 1):+.0f}%" for v in S.ratio(m).groupby(q, observed=True).median()))
    st = S.ref.strict.astype(bool)
    o.append(f"  strict subset ({st.sum()}): " + ", ".join(f"{m} {e[m][st].median():.1f}% within {S.within(m)[st].mean():.0f}%" for m in ("raw", main, "paw_intervals_cv", "cnn_shape_surgery")))
    for s, (u, x) in W.items():
        o.append(f"\n{s.upper()}, {len(u)} subjects, {x.rec.nunique()} recordings")
        full, g = "paw_full_transfer", np.random.default_rng(0).integers(0, len(u), (2000, len(u)))
        for m in ("raw", "median3", "constant", "cnn_transfer", "cnn_shape_transfer", "cal_transfer", "cal_shape_transfer", "paw_intervals_transfer", full, "paw_full_own", "paw_intervals_own"):
            if m in u:
                lo, hi = np.nanpercentile(np.nanmedian(u[m].to_numpy()[g], 1), [2.5, 97.5])
                bb = x[x.model == m].groupby("sub").b.median().median()
                o.append(f"  {m:24s} {u[m].median():5.1f}% ({lo:.1f}-{hi:.1f}) bias {bb:+.0f}%  p against full {paired(u[full], u[m]):.2g}")
        b = x.groupby(["sub", "model"]).pos_rms.median().unstack()
        o.append("  beat-time error, median ms: " + ", ".join(f"{m} {b[m].median():.1f}" for m in ("raw", "paw_intervals_transfer", full, "cnn_transfer", "cnn_shape_transfer"))
                 + f"; full against pulse times p={paired(b[full], b['paw_intervals_transfer']):.2g}, against uncorrected p={paired(b[full], b['raw']):.2g}, against CNN with shape p={paired(b[full], b['cnn_shape_transfer']):.2g}")
        b = x.groupby(["sub", "model"]).pos_rms_used.median().unstack()
        o.append("  the same over the beats used for HRV: " + ", ".join(f"{m} {b[m].median():.1f}" for m in ("raw", "paw_intervals_transfer", full, "cnn_transfer", "cnn_shape_transfer"))
                 + f"; full against pulse times p={paired(b[full], b['paw_intervals_transfer']):.2g}, against uncorrected p={paired(b[full], b['raw']):.2g}")
    return "\n".join(o)


# ------------------------------------------------------------------------------------------------------- figures
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                         "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
    return plt


def letters(axes, dx=-0.2):
    for a, t in zip(axes, "abcd"):
        a.text(dx, 1.03, t, transform=a.transAxes, weight="bold", fontsize=9.5)


def fig_examples(plt, out):
    """Two recordings: the intervals, and the model's spectra, gains and outputs."""
    x, sp = pd.read_csv(R / "examples_beats.csv"), pd.read_csv(R / "examples_spectra.csv")
    fig, ax = plt.subplots(2, 1, figsize=(3.4, 2.9), layout="constrained", sharex=True)
    for a, (k, g) in zip(ax, x.groupby("which", sort=False)):
        a.plot(g.beat, g.delay_change, color=ORANGE, lw=1.1, ls="--", label="Change of the delay")
        a.plot(g.beat, g.ecg, color=GREY, lw=1.3, label="ECG interval")
        a.plot(g.beat, g.ppg, "o", color=BLUE, ms=2.6, label="PPG interval")
        a.set(ylabel="Deviation (ms)", title=k, xlim=(0, 45))
    ax[1].set_xlabel("Beat")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, handlelength=1.5, columnspacing=1)
    letters(ax, -0.17)
    fig.savefig(out / "motivation.pdf")
    fig, ax = plt.subplots(2, 3, figsize=(7.0, 3.5), layout="constrained", sharex=True)
    for r, (k, g) in zip(ax, sp.groupby("which", sort=False)):
        r[0].semilogy(g.f, g.ppg, color=ORANGE, lw=1, label="PPG, measured")
        r[0].semilogy(g.f, g.ecg, color=GREY, lw=1, label="ECG, measured")
        r[0].semilogy(g.f, g.model_ppg, color=DARK, lw=1, ls="--", label="Model: heartbeats + jitter")
        r[1].plot(g.f, g.gain, color=BLUE, lw=1.4, label="Gain $G$: beat times")
        r[1].plot(g.f, np.sqrt(g.gain), color=BLUE, lw=1.4, ls="--", label="$G^{1/2}$: HRV")
        r[1].set_ylim(0, 1.05)
        r[2].semilogy(g.f, g.ecg, color=GREY, lw=1, label="ECG")
        r[2].semilogy(g.f, g.mmse, color=BLUE, lw=1.1, label="Best beat times")
        r[2].semilogy(g.f, g.hrv, color=BLUE, lw=1.1, ls="--", label="HRV train")
        lim = (min(g.ecg.min(), g.mmse.min()) * 0.7, g.ppg.max() * 1.5)
        r[0].set(ylim=lim, ylabel=f"{k}\nSpectrum (ms$^2$)")
        r[1].set_ylabel("Gain")
        r[2].set(ylim=lim, ylabel="Spectrum (ms$^2$)")
    for i, a in enumerate(ax[0]):
        a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=1, handlelength=2)
        ax[1, i].set_xlabel("Frequency (cycles per beat)")
    fig.savefig(out / "spectra.pdf")


def fig_theory(plt, out):
    t, s, h = pd.read_csv(R / "theory.csv.gz"), pd.read_csv(R / "spectra.csv"), pd.read_csv(R / "square_root_test.csv.gz")
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.75), layout="constrained")
    for c, n, col, ls in (("surgery", "Surgery", BLUE, "-"), ("finger sit", "Finger, sitting", GREY, "-"), ("finger walk", "Finger, walking", ORANGE, "--"),
                          ("finger run", "Finger, running", ORANGE, "-"), ("wrist", "Wrist", "#5B3A8C", "-.")):
        ax[0].plot(s.f, s[c], color=col, ls=ls, lw=1.2, label=n)
    ax[0].plot(s.f, 4 * np.sin(np.pi * s.f) ** 2, color=DARK, lw=1.6, ls=":", label="White jitter")
    ax[0].set(xlabel="Frequency (cycles per beat)", ylabel="Spectrum of the delay change", ylim=(0, 6.5), xlim=(0, 0.5))
    ax[0].legend(loc="upper left", borderaxespad=0.1)
    g = t[t.set == "surgery"]
    ax[1].hexbin(g.predicted.clip(1, 15), g.ratio.clip(0.8, 15), gridsize=34, xscale="log", yscale="log", mincnt=1, cmap="Blues", vmin=-15, vmax=90, linewidths=0.1)
    for a, mk, c in (("sit", "o", GREY), ("walk", "^", ORANGE), ("run", "s", ORANGE)):
        w = t[(t.set == "finger clip") & (t.act == a)]
        ax[1].plot(w.predicted, w.ratio, mk, color=c, ms=4, mec="white", mew=0.4, label=f"Finger, {dict(sit='sitting', walk='walking', run='running')[a]}")
    w = t[t.set == "wrist"]
    ax[1].plot(w.predicted, w.ratio, "D", color="#5B3A8C", ms=3.6, mec="white", mew=0.4, label="Wrist")
    ax[1].plot([1, 15], [1, 15], color=DARK, lw=0.9)
    ax[1].set(xlabel=r"Predicted inflation $\sqrt{1+\rho}$", ylabel="Observed inflation of RMSSD", xlim=(0.95, 16), ylim=(0.75, 16))
    for f in (ax[1].set_xticks, ax[1].set_yticks):
        f([1, 2, 5, 10], ["1", "2", "5", "10"])
    ax[1].minorticks_off()
    ax[1].legend(loc="upper left", handletextpad=0.2, borderaxespad=0.1)
    groups = [("Surgery", h.set == "surgery"), *((f"Finger, {n}", (h.set == "finger clip") & (h.act == a)) for a, n in (("sit", "sitting"), ("walk", "walking"), ("run", "running"))),
              ("Wrist", h.set == "wrist")]
    for y, (n, k) in enumerate(groups[::-1]):
        for c, col, mk, dy in (("best_beat_times", ORANGE, "o", 0.15), ("hrv_train", BLUE, "D", -0.15)):
            q = 100 * (np.percentile(h[c][k] / h.ecg[k], [25, 50, 75]) - 1)
            ax[2].plot(q[[0, 2]], [y + dy] * 2, color=col, lw=1.3)
            ax[2].plot(q[1], y + dy, mk, color=col, ms=4.5, label={"best_beat_times": "Best beat times, $G$", "hrv_train": "HRV train, $G^{1/2}$"}[c] if y == 0 else None)
    ax[2].plot([0, 0], [-0.5, 4.5], color=DARK, lw=0.8, ls=":")
    ax[2].set_yticks(range(5), [g[0] for g in groups[::-1]])
    ax[2].set(xlabel="RMSSD error (%)", ylim=(-0.5, 5.6))
    ax[2].legend(loc="upper left", borderaxespad=0.1)
    for a, l, dx in zip(ax, "abc", (-0.17, -0.2, -0.5)):
        a.text(dx, 1.03, l, transform=a.transAxes, weight="bold", fontsize=9.5)
    fig.savefig(out / "theory.pdf")


def fig_range(plt, S, out, panels, name):
    """RMSSD from the PPG against the ECG over the whole range, one point per patient; medians and middle halves of equal steps."""
    t = S.ref.rmssd_ref
    edges = np.exp(np.linspace(np.log(1.9), np.log(170), 10))
    fig, axes = plt.subplots(1, len(panels), figsize=(7.1, 2.85), layout="constrained", sharex=True, sharey=True)
    lim = np.array([1.2, 260])
    for ax, (m, title, c) in zip(axes, panels):
        y = S.v["rmssd"][m]
        band = ax.fill_between(lim, lim / 1.5, lim * 1.5, color="#ECECEC", lw=0, zorder=0)
        eq, = ax.plot(lim, lim, color="#444444", lw=0.9, ls="--", zorder=1)
        ax.scatter(t, y.clip(lim[0] * 1.03, lim[1] / 1.03), s=3.5, color=c, alpha=0.28, lw=0, rasterized=True, zorder=2)
        for lo, hi in zip(edges[:-1], edges[1:]):
            k = (t >= lo) & (t < hi)
            q = np.nanpercentile(y[k], [25, 50, 75])
            med = ax.errorbar(np.sqrt(lo * hi), q[1], [[q[1] - q[0]], [q[2] - q[1]]], fmt="o", color="black", mfc="white", mew=1.1, ms=4.2, lw=1.1, capsize=2, zorder=3)
        r = np.corrcoef(np.log(t), np.log(y))[0, 1]
        ax.text(0.97, 0.04, f"{S.within(m).mean():.0f}% within 1.5×\nr = {r:.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, title=title, aspect="equal")
        for f in (ax.set_xticks, ax.set_yticks):
            f([2, 5, 10, 20, 50, 100, 200], ["2", "5", "10", "20", "50", "100", "200"])
        ax.minorticks_off()
    axes[0].set_ylabel("RMSSD from PPG (ms)")
    axes[len(axes) // 2].set_xlabel("RMSSD from ECG (ms)")
    fig.legend([eq, band, med], ["Equal to ECG", "Within 1.5×", "Median and middle half of patients"], loc="outside lower center", ncols=3)
    fig.savefig(out / name, dpi=400)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "paper")
    a = ap.parse_args()
    global R
    R = a.results
    a.out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(R / "scores.csv.gz", low_memory=False)
    S, W = Surgery(d), {s: wearable(d, s) for s in ("finger clip", "wrist")}
    (a.out / "accuracy.tex").write_text(table_accuracy(S))
    p = pd.read_csv(R / "scores_points.csv.gz", low_memory=False)
    P = point_errors(d, p)
    (a.out / "points.tex").write_text(table_points(P))
    (a.out / "activity.tex").write_text(table_activity(by_activity(p), P))
    t = numbers(S, W, d) + "\n" + point_numbers(S, P, d, p)
    (a.out / "numbers.txt").write_text(t + "\n")
    print(t)
    plt = style()
    fig_examples(plt, a.out)
    fig_theory(plt, a.out)
    fig_range(plt, S, a.out, (("raw", "Uncorrected PPG", ORANGE), ("paw_intervals_cv", "PAW, pulse times only", GREY), ("paw_full_cv", "PAW, full", BLUE)), "accuracy.pdf")


if __name__ == "__main__":
    main()
