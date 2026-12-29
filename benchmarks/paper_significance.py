#!/usr/bin/env python3
"""Constant baselines and the paper's comparisons of PAW with the other methods, from the stored per-window scores.

    PPG2ECG_RESULTS=results/paper python benchmarks/paper_significance.py

The constant is the median ECG value of the other patients (strict cohort), of the other folds' patients (less strict cohort), or
of the other subjects in the same activity (wearable). Paired Wilcoxon signed-rank tests, Holm-adjusted over all methods and
indices of a cohort. Writes paper/constant.csv and paper/significance.csv. Run it after every other step.
"""
import os
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

R = Path(os.environ.get("PPG2ECG_RESULTS", "results/paper"))
INDICES = ("rmssd_ms", "sdnn_ms", "hf_power_ms2", "lf_hf_ratio")


def test(a, b):
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    return len(j), wilcoxon(j.a, j.b).pvalue


def holm(p):
    out, last = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        last = out[k] = max(last, min(1.0, p[k] * (len(p) - i)))
    return out


def family(name, paw, others):
    """``others``: {(method, index): errors}; ``paw``: {index: errors}. One Holm family."""
    t = {k: test(paw[k[1]], v) for k, v in others.items()}
    h = holm({k: p for k, (_, p) in t.items()})
    return [{"cohort": name, "versus": k[0], "index": k[1], "n": n, "paw_mean": paw[k[1]].mean(), "other_mean": others[k].mean(),
             "paw_median": paw[k[1]].median(), "other_median": others[k].median(), "p": p, "p_holm": h[k]} for k, (n, p) in t.items()]


def strict():
    s, p = pd.read_csv(R / "strict_eval" / "by_case.csv"), pd.read_csv(R / "paper" / "strict_theory_by_case.csv")
    corr = s.stage == "learned_corrected_then_clean"
    sel = {"uncorrected": s[s.stage == "raw_ppg"], "median-3": s[s.stage == "adaptive_median3_only"],
           "cnn": s[corr & (s.model == "cnn")], "calibrated": s[corr & (s.model == "calibrated")]}
    paw, oth = {}, {}
    for q in INDICES:
        paw[q] = p[p.stage == "learned_posterior"].groupby("case")["abs_err_" + q].mean()
        oth.update({(k, q): d.groupby("case")["abs_err_" + q].mean() for k, d in sel.items()})
        e = s.drop_duplicates("case").set_index("case")["ecg_" + q]
        oth["constant", q] = pd.Series({c: abs(e[c] - e.drop(c).median()) for c in e.index})
    return family("strict", paw, oth), {q: ("strict", oth["constant", q].mean(), "mean") for q in INDICES}


def less_strict():
    f = pd.read_csv(R / "theory_frequency" / "errors.csv")
    f = f[f.data == "vitaldb"]
    e = pd.read_csv(R / "vitaldb_cv_e2e" / "by_window.csv").drop_duplicates("segment").set_index("segment")
    ref = pd.read_csv(R / "causal_theory" / "vitaldb_by_window.csv").drop_duplicates("segment").set_index("segment")
    err = {(m, q): f[f.method == m].set_index("unit")["err_" + q].abs() for m in f.method.unique() for q in INDICES}
    ok = err["theory posterior", "rmssd_ms"].dropna().index
    fold = e.fold.reindex(ok)
    for q, c in (("rmssd_ms", "ref_rmssd"), ("sdnn_ms", "ref_sdnn")):
        v = ref[c].reindex(ok)
        err["constant", q] = (v - fold.map({k: v[fold != k].median() for k in range(5)})).abs()
    group = f.drop_duplicates("unit").set_index("unit").group
    rows, const = [], []
    for g in ("sinus", "ectopy", "irregular"):
        u = group.index[group == g]
        x = {k: v.reindex(u) for k, v in err.items()}
        rows += family("less strict, " + g, {q: x["theory posterior", q] for q in INDICES}, {k: v for k, v in x.items() if not k[0].startswith("theory")})
        const += [("less strict, " + g, q, x["constant", q].median()) for q in ("rmssd_ms", "sdnn_ms")]
    return rows, const


def wearable():
    w, v = pd.read_csv(R / "wearable_loso" / "by_record.csv"), pd.read_csv(R / "vitaldb_cv" / "wearable_by_record.csv")
    s = pd.read_csv(R / "structured_posterior" / "wearable_by_record.csv")
    s = s[(s.input == "pleth2") & (s.hrv_from == "posterior")]
    a, q = pd.read_csv(R / "paper" / "jitter_estimators" / "autoadapt_online.csv"), pd.read_csv(R / "quality" / "results.csv")
    e = lambda d: d.set_index("record").err_rmssd_ms.abs()  # noqa: E731
    t = pd.DataFrame({"uncorrected": e(w[w.stage == "clean_only"]), "median-3": e(w[w.stage == "median3_only"]), "cnn": e(w[w.stage == "wearable|cnn|42"]),
                      "calibrated": e(w[w.stage == "wearable|calibrated|42"]), "PAW": e(s[s.setting == "wearable"]),
                      "PAW, VitalDB": e(s[s.setting == "vitaldb"]), "PAW, auto-adapted": e(a[a.setting == "auto, causal"])}).dropna()
    ecg = w[w.stage == "clean_only"].set_index("record").ecg_rmssd_ms.reindex(t.index)
    sub, act = (t.index.str.split("_").str[i] for i in (0, 1))
    t["constant"] = [abs(ecg.iloc[i] - ecg[(act == act[i]) & (sub != sub[i])].median()) for i in range(len(t))]
    q = q[(q.test == "wearable_hrv") & (q.setting == "wearable") & (q.gate == "gate")].set_index("record")["abs"]
    rows = []
    for g in ("all", "sit", "walk", "run"):
        x = t if g == "all" else t[act == g]
        k = {"rmssd_ms": x["PAW"]}
        rows += family("wearable, " + g, k, {(m, "rmssd_ms"): x[m] for m in ("uncorrected", "median-3", "cnn", "calibrated", "constant")})
        k = {"rmssd_ms": x["PAW, auto-adapted"]}
        rows += family("wearable, auto-adapted, " + g, k, {(m, "rmssd_ms"): x[m] for m in ("PAW, VitalDB", "PAW", "uncorrected", "median-3", "constant")})
        c = x["constant"].rename("c").to_frame().join(q.rename("p"), how="inner").dropna()
        rows += family("wearable, validity gate, " + g, {"rmssd_ms": c.p}, {("constant", "rmssd_ms"): c.c})
    return rows, [("wearable, " + g, "rmssd_ms", t.constant[act == g].median()) for g in ("sit", "walk", "run")]


if __name__ == "__main__":
    s, cs = strict()
    l, cl = less_strict()
    w, cw = wearable()
    const = pd.DataFrame([("strict (mean)", q, v[1]) for q, v in cs.items()] + cl + cw, columns=["cohort", "index", "error"])
    out = pd.DataFrame(s + l + w)
    const.to_csv(R / "paper" / "constant.csv", index=False)
    out.to_csv(R / "paper" / "significance.csv", index=False)
    print(const.round(2).to_string(index=False))
    print(out.assign(**{c: out[c].map("{:.2g}".format) for c in ("p", "p_holm")}).round(2).to_string(index=False))
