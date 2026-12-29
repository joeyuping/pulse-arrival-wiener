#!/usr/bin/env python3
"""LaTeX tables of the journal paper's Discussion, from saved results only:

    model_size.tex   parameter-map ablation (paper_hyper_ablation.py; posterior loss) + the two final candidates
                     under the spectral loss (paper_half_loss.py)
    physiology.tex   coupling kappa and reference-signal extensions (paper_ext.py)

    PPG2ECG_RESULTS=results/paper PYTHONPATH="src;benchmarks" python benchmarks/paper_tables_ext.py <out_dir>
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

R = Path(os.environ.get("PPG2ECG_RESULTS", "results/paper")) / "paper"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "tables"


def p_fmt(p):
    if not np.isfinite(p):
        return "---"
    if p >= 0.01:
        return f"{p:.2f}"
    e = int(np.floor(np.log10(p)))
    return f"$10^{{{e}}}$" if p < 1e-3 else f"{p:.3f}"


def stat(x, data):
    v = x.dropna().abs()
    return v.mean() if data == "strict" else v.median()


def model_size():
    a = pd.concat([pd.read_csv(R / "hyper_ablation" / "errors.csv"),
                   pd.read_csv(R / "hyper_ablation" / "errors_wearable.csv")], ignore_index=True)
    rows = [("fixed", "Fixed $\\boldsymbol{\\theta}_0$ (no adaptation)"), ("sigma-lin", "Linear, $\\sigma^2$ only"),
            ("scale-lin", "Linear, $q$ and $\\sigma^2$"), ("lin-2", "Linear, two statistics"),
            ("linear", "Linear, all (\\paw{})"), ("h4", "MLP, 4 tanh units"), ("h8", "MLP, 8 tanh units"),
            ("h16", "MLP, 16 tanh units")]
    cols = [("strict", "strict"), ("less strict", "sinus"), ("wearable loso", None), ("wearable vitaldb", None)]

    def cell(v, data, grp):
        x = a[(a.variant == v) & (a.data == data) & ((a.group == grp) if grp else True)]
        return stat(x.err_rmssd_ms, data), x

    lines = []
    for v, lab in rows:
        par = int(a[a.variant == v].params.iloc[0])
        vals = []
        for data, grp in cols:
            m, x = cell(v, data, grp)
            if v == "linear":
                vals.append(f"{m:.2f}")
                continue
            _, y = cell("linear", data, grp)
            pv = pd.merge(x[["unit", "err_rmssd_ms"]], y[["unit", "err_rmssd_ms"]], on="unit").dropna()
            p = wilcoxon(pv.err_rmssd_ms_x.abs(), pv.err_rmssd_ms_y.abs()).pvalue
            vals.append(f"{m:.2f}" + ("$^{*}$" if p < 0.05 else ""))
        lf = stat(a[(a.variant == v) & (a.data == "strict")].err_lf_hf_ratio, "strict")
        lines.append(f"{lab} & {par} & " + " & ".join(vals) + f" & {lf:.2f} \\\\")
    h = pd.concat([pd.read_csv(R / "half_loss" / "errors.csv"), pd.read_csv(R / "half_loss" / "errors_wearable.csv")])
    h = h[(h.loss == "half") & (h.method == "G^1/2 beats")]
    h["data"] = h.data.replace({"wearable": "wearable loso"})
    spec = []
    for arch, lab in (("linear", "Linear, all (\\paw{})"), ("h16", "MLP, 16 tanh units")):
        vals = []
        for data, grp in cols[:3]:
            x = h[(h.arch == arch) & (h.data == data) & ((h.group == grp) if grp else True)]
            vals.append(f"{stat(x.err_rmssd_ms, data):.2f}")
        lf = stat(h[(h.arch == arch) & (h.data == "strict")].err_lf_hf_ratio, "strict")
        spec.append(f"{lab} & {40 if arch == 'linear' else 202} & " + " & ".join(vals) + f" & --- & {lf:.2f} \\\\")
    tex = "\n".join([
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{@{}lrccccc@{}}",
        "\\toprule",
        " & & \\multicolumn{4}{c}{RMSSD error (ms)} & LF/HF \\\\",
        "\\cmidrule(lr){3-6}\\cmidrule(l){7-7}",
        "Parameter map & Params & Strict & Sinus & Wearable & VitalDB$\\to$wearable & Strict \\\\",
        "\\midrule",
        "\\multicolumn{7}{@{}l}{\\textit{Posterior loss}} \\\\",
        *lines,
        "\\midrule",
        "\\multicolumn{7}{@{}l}{\\textit{Spectral loss (HRV beat train)}} \\\\",
        *spec,
        "\\bottomrule",
        "\\end{tabular}"])
    (OUT / "model_size.tex").write_text(tex + "\n", encoding="utf-8")
    print(tex)


def physiology():
    d = pd.concat([pd.read_csv(p) for p in sorted((R / "ext").glob("errors_cv*.csv")) +
                   sorted((R / "ext").glob("errors_wearable*.csv"))], ignore_index=True)
    d = d[d.method == "posterior"]
    rows = [("linear", "None (\\paw{})"), ("kappa1", "Coupling $\\kappa$"), ("amp", "Pulse amplitude"),
            ("base", "Pulse baseline"), ("amp+base", "Amplitude + baseline"),
            ("kappa+amp+base", "$\\kappa$ + amplitude + baseline"), ("mc", "Other-channel offset")]
    cols = [("strict", "strict"), ("less strict", "sinus"), ("wearable loso", "sit"), ("wearable loso", "walk"),
            ("wearable loso", "run"), ("wearable vitaldb", None)]
    lines = []
    for v, lab in rows:
        vals = []
        for data, grp in cols:
            x = d[(d.variant == v) & (d.data == data) & ((d.group == grp) if grp else True)]
            if x.empty:
                vals.append("---")
                continue
            m = stat(x.err_rmssd_ms, data)
            star = ""
            if v != "linear":
                y = d[(d.variant == "linear") & (d.data == data) & ((d.group == grp) if grp else True)]
                pv = pd.merge(x[["unit", "err_rmssd_ms"]], y[["unit", "err_rmssd_ms"]], on="unit").dropna()
                if len(pv) > 5 and wilcoxon(pv.err_rmssd_ms_x.abs(), pv.err_rmssd_ms_y.abs()).pvalue < 0.05:
                    star = "$^{+}$" if np.median(pv.err_rmssd_ms_x.abs() - pv.err_rmssd_ms_y.abs()) < 0 else "$^{-}$"
            vals.append(f"{m:.2f}{star}")
        lines.append(f"{lab} & " + " & ".join(vals) + " \\\\")
    tex = "\n".join([
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{@{}lcccccc@{}}",
        "\\toprule",
        " & \\multicolumn{2}{c}{VitalDB} & \\multicolumn{3}{c}{Wearable (LOSO)} & VitalDB$\\to$ \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}",
        "Added to the model & Strict & Sinus & Sit & Walk & Run & wearable \\\\",
        "\\midrule",
        *lines,
        "\\bottomrule",
        "\\end{tabular}"])
    (OUT / "physiology.tex").write_text(tex + "\n", encoding="utf-8")
    print(tex)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    model_size()
    physiology()
