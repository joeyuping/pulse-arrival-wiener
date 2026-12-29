#!/usr/bin/env python3
"""Which HRV indices does the HRV beat train serve?  Every NeuroKit2 index, ECG vs PPG-derived series.

The theory guarantees the beat train an unbiased spectrum (E|Y(f)|^2 = S_E(f)), so it predicts which indices come out
right: those whose expectation is a quadratic form of the intervals, i.e. a weighted integral of the spectrum
(SDNN, RMSSD, SDSD, SD1, SD2, band powers, DFA fluctuation, ...) and smooth functions of them (ratios, logs,
normalised powers). It predicts nothing for indices that depend on the distribution or the order of the intervals
beyond second order (entropy, fragmentation, deceleration capacity, Poincare asymmetry, pNNx with heavy tails), and
the beat train keeps part of the jitter, so per-beat indices may be worse than from the MMSE beats.

Series per window, all scored by NeuroKit2 with library defaults against the ECG intervals of the same beats:
    prv    uncorrected PPG intervals
    mmse   PAW MMSE intervals
    train  PAW HRV beat train (G^1/2)
Data: strict cohort (every PPG beat paired with its R peak), five-fold patient CV within the cohort (folds of
paper_strict_cv.py, the paper model); wearable recordings, leave one subject out, gap-free runs of >= MIN_BEATS beats.

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper_nk python benchmarks/paper_all_indices.py [strict|wearable|report]
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

SERIES = ("ecg", "prv", "mmse", "train")
MIN_BEATS = 200


def nk_indices(t_end_s, ibi_ms):
    """All NeuroKit2 HRV indices (time, frequency, nonlinear) of one gap-free interval series."""
    import neurokit2 as nk

    from ppg2ecg.hrv import neurokit_input

    inp = neurokit_input(t_end_s, ibi_ms)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fn in (nk.hrv_time, nk.hrv_frequency, nk.hrv_nonlinear):
            try:
                r = fn(inp) if fn is not nk.hrv_frequency else fn(inp, normalize=False)
                out.update({k: float(v) for k, v in r.iloc[0].items()})
            except Exception:
                pass
    return out


def window_rows(m, unit, t_ppg, t_ecg, data):
    t_ppg, t_ecg = np.asarray(t_ppg, float), np.asarray(t_ecg, float)
    ser = {"ecg": np.diff(t_ecg) * 1000, "prv": np.diff(t_ppg) * 1000,
           "mmse": m.posterior_parts(t_ppg)[0], "train": m.spectral_ibi(t_ppg)}
    rows = []
    for s, x in ser.items():
        stamp = t_ecg[1:] if s == "ecg" else t_ppg[1:]
        for k, v in nk_indices(stamp, x).items():
            rows.append({"data": data, "unit": unit, "series": s, "index": k, "value": v})
    return rows


def strict_job(k):
    from devmodels import dev_table
    from mixed_training import make
    from ppg2ecg.evaluation import case_folds

    t0 = time.time()
    strict = dev_table()
    folds = case_folds(strict, 5)
    m = make("structured", 42).fit(strict[folds != k])
    rows = []
    for case, g in strict[folds == k].groupby("case", sort=False):
        rows += window_rows(m, case, g.ppg_time_s.to_numpy(), g.ecg_time_s.to_numpy(), "strict")
    print(f"  strict fold {k}: {time.time() - t0:.0f} s", flush=True)
    return rows


def wearable_job(subj):
    from mixed_training import make
    from structured_posterior import wearable_records
    from train_cnn_on_noisy import noisy_runs_table

    t0 = time.time()
    W = wearable_records()
    m = make("structured", 42).fit(noisy_runs_table([v["seg"] for k, v in W.items() if k.split("_")[0] != subj]))
    rows = []
    for rec in [k for k in W if k.split("_")[0] == subj]:
        try:
            tab = noisy_runs_table([W[rec]["seg"]])
        except ValueError:                      # no run of paired beats long enough
            continue
        for case, g in tab.groupby("case", sort=False):
            if len(g) >= MIN_BEATS:
                rows += window_rows(m, f"{rec}/{case}", g.ppg_time_s.to_numpy(), g.ecg_time_s.to_numpy(),
                                    f"wearable {rec.split('_')[1]}")
    print(f"  wearable {subj}: {time.time() - t0:.0f} s", flush=True)
    return rows


def report(out):
    d = pd.concat([pd.read_csv(p) for p in sorted(out.glob("values_*.csv"))], ignore_index=True)
    w = d.pivot_table(index=["data", "unit", "index"], columns="series", values="value").reset_index()
    w = w[np.isfinite(w.ecg)]
    rows = []
    for (data, idx), g in w.groupby(["data", "index"]):
        r = {"data": data, "index": idx, "n": len(g), "ecg_median": g.ecg.median()}
        scale = np.nanmedian(np.abs(g.ecg)) + 1e-12
        for s in ("prv", "mmse", "train"):
            e = g[s] - g.ecg
            r[f"{s}_relbias"] = np.nanmedian(e) / scale
            r[f"{s}_relmae"] = np.nanmedian(np.abs(e)) / scale
            r[f"{s}_rho"] = g[[s, "ecg"]].corr("spearman").iloc[0, 1]
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.float_format", "{:.3f}".format)
    for data, g in t.groupby("data"):
        print(f"\n== {data}: median error relative to the median |ECG value|; Spearman rho with ECG")
        print(g.drop(columns="data").set_index("index").to_string())


def main():
    from devmodels import RESULTS

    out = RESULTS / "paper" / "all_indices"
    out.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    jobs = int(os.environ.get("AI_JOBS", os.environ.get("PPG2ECG_JOBS", str(os.cpu_count()))))
    if what in ("all", "strict"):
        res = Parallel(n_jobs=min(jobs, 5))(delayed(strict_job)(k) for k in range(5))
        pd.DataFrame(sum(res, [])).to_csv(out / "values_strict.csv", index=False)
    if what in ("all", "wearable"):
        from structured_posterior import wearable_records

        subs = sorted({k.split("_")[0] for k in wearable_records()}, key=lambda s: int(s[1:]))
        res = Parallel(n_jobs=jobs)(delayed(wearable_job)(s) for s in subs)
        pd.DataFrame(sum(res, [])).to_csv(out / "values_wearable.csv", index=False)
    report(out)
    latex_table(out)


if __name__ == "__main__" and (len(sys.argv) < 2 or sys.argv[1] != "table"):
    main()


TABLE = [("Spectrum-determined", [("RMSSD", "RMSSD"), ("SDNN", "SDNN"), ("HF", "HF power"), ("LFHF", "LF/HF"),
                                  ("SD1SD2", "SD1/SD2"), ("DFA_alpha1", r"DFA $\alpha_1$")]),
         ("Entropy, complexity", [("SampEn", "SampEn"), ("ApEn", "ApEn"), ("FuzzyEn", "FuzzyEn"), ("LZC", "LZC"),
                                  ("HFD", "Higuchi FD"), ("Symbolic_EqualProb4_2UV", "Symbolic 2UV")]),
         ("Distribution", [("pNN20", "pNN20"), ("pNN50", "pNN50"), ("TINN", "TINN")]),
         ("Fragmentation", [("PIP", "PIP"), ("IALS", "IALS"), ("PSS", "PSS")]),
         ("Asymmetry", [("C1a", r"$C_{1a}$"), ("PI", "Porta index")]),
         ("Other", [("ShanEn", "Shannon entropy"), ("MFDFA_alpha1_Width", r"MFDFA $\alpha_1$ width")])]
COLS = [("strict", "Anesthetized"), ("wearable sit", "Sitting"), ("wearable walk", "Walking"), ("wearable run", "Running")]


def latex_table(out):
    """Supplementary table: median |error| relative to the median ECG value, PRV / MMSE / beat train."""
    t = pd.read_csv(out / "summary.csv")
    t["i"] = t["index"].str.replace("HRV_", "", regex=False)
    lines = []
    for grp, items in TABLE:
        lines.append(rf"\multicolumn{{13}}{{@{{}}l}}{{\textit{{{grp}}}}} \\")
        for key, lab in items:
            cells = [lab]
            for data, _ in COLS:
                r = t[(t.data == data) & (t.i == key)]
                if r.empty or abs(r.ecg_median.iloc[0]) < 1e-9:
                    cells += ["--"] * 3
                    continue
                v = [r[f"{s}_relmae"].iloc[0] for s in ("prv", "mmse", "train")]
                best = int(np.nanargmin(v))
                cells += [(rf"\textbf{{{x:.2f}}}" if j == best else f"{x:.2f}") for j, x in enumerate(v)]
            lines.append(" & ".join(cells) + r" \\")
    n = {data: int(t[t.data == data].n.max()) for data, _ in COLS if (t.data == data).any()}
    head = " & ".join([""] + [rf"\multicolumn{{3}}{{c}}{{{lab} ($n={n.get(d, 0)}$)}}" for d, lab in COLS]) + r" \\"
    sub = " & ".join(["Index"] + ["PRV & MMSE & Train"] * 4) + r" \\"
    tex = "\n".join([r"\begin{tabular}{@{}l" + "rrr" * 4 + "@{}}", r"\toprule", head,
                     "".join(rf"\cmidrule(lr){{{2 + 3 * k}-{4 + 3 * k}}}" for k in range(4)), sub, r"\midrule",
                     *lines, r"\bottomrule", r"\end{tabular}"])
    (out.parent / "tables").mkdir(parents=True, exist_ok=True)
    (out.parent / "tables" / "all_indices.tex").write_text(tex + "\n", encoding="utf-8")
    return tex


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "table":
    from devmodels import RESULTS

    print(latex_table(RESULTS / "paper" / "all_indices"))
