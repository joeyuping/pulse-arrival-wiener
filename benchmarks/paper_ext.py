#!/usr/bin/env python3
"""Physiological extensions of the PAW filter (benchmarks/theory_ext.py): coupling kappa, respiratory references
(pulse amplitude, baseline) and the multi-channel jitter reference.

Parts (argument; default all):
    diag      with the ECG: true arrival fluctuation d_n per window, measured coupling kappa (slope of the delay
              difference on the ECG interval difference), and the share of the fast delay (d - 9-beat rolling
              median) that each reference predicts (2-fold within-window R^2, taps n and n-1); strict VitalDB
              windows (anesthetized) and the wearable records (sit / walk / run)
    cv        VitalDB patient 5-fold CV (less strict cohort, seed 42): less strict held-out windows end to end and
              strict windows (paper_strict.py protocol); the whole-cohort model is also applied to the wearable data
    wearable  leave-one-subject-out on the 22 adults (pleth_2, validity gate), incl. the multi-channel reference
All variants use the linear parameter map and the published (posterior RMSSD) loss.

    PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper PYTHONPATH="src;benchmarks" python benchmarks/paper_ext.py [diag|cv|wearable|report]
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

import paper_hyper_ablation as A
from devmodels import NOISY, RESULTS, STRICT, dev_table
from paper_half_loss import K, three_ways
from ppg2ecg.dataset import load_cohort, load_segment
from ppg2ecg.hrv import hrv_metrics
from theory_ext import ExtFilter, RefLookup, add_ref_columns, beat_refs, prep_ref
from train_cnn_on_noisy import noisy_runs_table
from vitaldb_cv_e2e import detections, nn_edit

OUT = RESULTS / "paper" / "ext"
JOBS = int(os.environ.get("EXT_JOBS", os.environ.get("PPG2ECG_JOBS", str(os.cpu_count()))))
TAG = os.environ.get("EXT_TAG", "")                      # output-file suffix for added variants
VARIANTS = {"linear": (False, ()), "kappa": (True, ()), "amp": (False, ("amp",)), "base": (False, ("base",)),
            "amp+base": (False, ("amp", "base")), "kappa+amp+base": (True, ("amp", "base")), "kappa1": (1.0, ())}
WVARIANTS = {**VARIANTS, "mc": (False, ("mc",)), "kappa+amp+base+mc": (True, ("amp", "base", "mc"))}
NAMES = ("amp", "base", "mc")


# ------------------------------------------------------------------ references
def vitaldb_lookups():
    """name -> {"train": RefLookup at the cohort's paired beats, "eval": RefLookup at the detected peaks}."""
    cache = OUT / "vitaldb_refs.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    out = {}
    for s in load_cohort(NOISY):
        w = load_segment(NOISY / f"{s.name}.npz", load_waveforms=True)
        fs, R, P, C = detections(s.name)
        out[s.name] = {"train": RefLookup(w.ppg_peak_idx / w.fs, beat_refs(w.ppg, w.fs, w.ppg_peak_idx), ("amp", "base")),
                       "eval": RefLookup(P / fs, beat_refs(w.ppg, w.fs, P), ("amp", "base"))}
    for s in load_cohort(STRICT):
        w = load_segment(STRICT / f"{s.name}.npz", load_waveforms=True)
        out[f"strict:{s.name}"] = {"train": RefLookup(w.ppg_peak_idx / w.fs, beat_refs(w.ppg, w.fs, w.ppg_peak_idx),
                                                      ("amp", "base"))}
    pd.to_pickle(out, cache)
    return out


def wearable_lookups():
    """record -> RefLookup (amp, base, mc) at the evaluation peaks of pleth_2."""
    import wfdb

    from per_beat_noise import align
    from ppg2ecg.detection import detect_ppg_peaks
    from ppg_polarity import decide
    from ptt_to_vitaldb import PTT

    cache = OUT / "wearable_refs.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    W = A.wearable_inputs()
    out = {}
    for rec, v in W.items():
        r = wfdb.rdrecord(str(PTT / rec))
        fs = float(r.fs)
        x = -r.p_signal[:, r.sig_name.index("pleth_2")]
        t2 = v["t"]
        refs = beat_refs(x, fs, np.round(t2 * fs).astype(int))
        offs = []
        for c in ("pleth_1", "pleth_3", "pleth_4", "pleth_5", "pleth_6"):
            sig = r.p_signal[:, r.sig_name.index(c)]
            tc = detect_ppg_peaks(sig, fs, polarity=decide(sig, fs)["skew"]) / fs
            o = pd.Series(align(t2, tc))
            offs.append((o - o.rolling(9, center=True, min_periods=3).median()).to_numpy() * 1000)
        refs["mc"] = np.nanmedian(np.array(offs), axis=0)
        out[rec] = RefLookup(t2, refs, NAMES)
    pd.to_pickle(out, cache)
    return out


def bound(m, lookup):
    names = m.refs
    return m.bind(lambda t: [v for n, v in zip(lookup.names, lookup(t)) if n in names]) if names else m


def lookup_for(lk, names):
    return RefLookup(lk.t, {n: lk.refs[n] for n in names if n in lk.refs}, tuple(n for n in names if n in lk.refs))


# ------------------------------------------------------------------ diagnostics
def r2_cv(y, X):
    """2-fold (first / second half) out-of-sample R^2 of y on X (with intercept)."""
    n = len(y)
    h = n // 2
    res = []
    for tr, te in ((slice(0, h), slice(h, n)), (slice(h, n), slice(0, h))):
        Xt = np.c_[np.ones(len(y[tr])), X[tr]]
        b = np.linalg.lstsq(Xt, y[tr], rcond=None)[0]
        res.append(y[te] - np.c_[np.ones(len(y[te])), X[te]] @ b)
    e = np.concatenate(res)
    return 1 - np.mean(e ** 2) / np.var(y)


def diag_window(te, tp, refs, meta):
    d = (tp - te) * 1000
    x = np.diff(te) * 1000
    dd, dx = np.diff(d)[1:], np.diff(x)
    ok = np.isfinite(dd) & np.isfinite(dx) & (np.abs(dx) < 200)
    kappa = float(np.polyfit(dx[ok], dd[ok], 1)[0]) if ok.sum() > 30 else np.nan
    corr = float(np.corrcoef(dx[ok], dd[ok])[0, 1]) if ok.sum() > 30 else np.nan
    fast = (pd.Series(d) - pd.Series(d).rolling(9, center=True, min_periods=3).median()).to_numpy()
    row = {**meta, "kappa_meas": kappa, "corr_dd_dx": corr, "var_fast": float(np.nanvar(fast))}
    lag = lambda r: np.r_[r[:1], r[:-1]]
    for n, r in {**refs, "ecg_x": np.r_[x[:1], x]}.items():
        r = prep_ref(r) if n != "ecg_x" else r - np.mean(r)
        X = np.c_[r, lag(r)]
        good = np.isfinite(fast) & np.isfinite(X).all(1)
        row[f"r2_{n}"] = r2_cv(fast[good], X[good]) if good.sum() > 60 else np.nan
    return row


def part_diag():
    rows = []
    L = vitaldb_lookups()
    for s in load_cohort(STRICT):
        te, tp = s.ecg_times_s, s.ppg_times_s
        lk = L[f"strict:{s.name}"]["train"]
        rows.append(diag_window(te, tp, dict(zip(lk.names, lk(tp))), {"data": "vitaldb strict", "group": "anesthetized",
                                                                      "unit": s.name}))
    W, WL = A.wearable_inputs(), wearable_lookups()
    for rec, v in W.items():
        s = v["seg"]
        te, tp = s.ecg_times_s, s.ppg_times_s
        lk = WL[rec]
        rows.append(diag_window(te, tp, dict(zip(lk.names, lk(tp))), {"data": "wearable", "group": rec.split("_")[1],
                                                                      "unit": rec}))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "diag.csv", index=False)
    report_diag(d)


def report_diag(d=None):
    d = pd.read_csv(OUT / "diag.csv") if d is None else d
    pd.set_option("display.width", 250, "display.float_format", "{:.3f}".format)
    cols = ["kappa_meas", "corr_dd_dx", "var_fast", "r2_amp", "r2_base", "r2_mc", "r2_ecg_x"]
    print("\n== diagnostics (median over windows): measured coupling, fast-delay variance (ms^2), out-of-sample R^2")
    print(d.groupby("group")[[c for c in cols if c in d]].median().to_string())
    print(d.groupby("group").size().to_string())


# ------------------------------------------------------------------ training / evaluation
def make(variant, table):
    kappa, refs = WVARIANTS[variant]
    return ExtFilter(kappa=kappa, refs=refs).fit(table)


def cv_job(variant, k, train_names, test_names, strict_te, L, W=None, WL=None):
    t0 = time.time()
    segs = {s.name: s for s in load_cohort(NOISY)}
    kappa, refs = VARIANTS[variant]
    table = noisy_runs_table([segs[n] for n in train_names])
    if refs:
        table = add_ref_columns(table, {n: L[n]["train"] for n in train_names}, refs)
    m = ExtFilter(kappa=kappa, refs=refs).fit(table)
    rows, thetas = [], []
    for name in test_names:
        fs, R, P, C = detections(name)
        if len(R) < 60 or len(P) < 60:
            continue
        nn_ = nn_edit(np.diff(R) / fs * 1000)
        odd = ~(np.nan_to_num(C, nan=0.0) >= 0.85)
        nn_[odd[1:] | odd[:-1]] = np.nan
        pct = 100 * np.mean(~np.isfinite(nn_))
        grp = "sinus" if pct < 5 else "ectopy" if pct < 20 else "irregular"
        mb = bound(m, lookup_for(L[name]["eval"], refs))
        ref = hrv_metrics(R[1:] / fs, nn_)
        for lab, h in three_ways(mb, P / fs).items():
            rows.append({"data": "less strict", "unit": name, "group": grp, "method": lab,
                         **{f"err_{q}": h[q] - ref[q] for q in K}})
    for case, g in strict_te.groupby("case", sort=False):
        e, t = g.ecg_time_s.to_numpy(float), g.ppg_time_s.to_numpy(float)
        mb = bound(m, lookup_for(L[f"strict:{case}"]["train"], refs))
        ref = hrv_metrics(e[1:], np.diff(e) * 1000)
        for lab, h in three_ways(mb, t).items():
            rows.append({"data": "strict", "unit": case, "group": "strict", "method": lab,
                         **{f"err_{q}": h[q] - ref[q] for q in K}})
        thetas.append({"data": "strict", "unit": case, **{f"th{i}": v for i, v in enumerate(mb.theta(t))}})
    if W is not None:                                   # whole-cohort model on the wearable data (no mc reference)
        for rec, v in W.items():
            mb = bound(m, lookup_for(WL[rec], refs))
            for lab, h in three_ways(mb, v["t"], valid=v["valid"]).items():
                rows.append({"data": "wearable vitaldb", "unit": rec, "group": rec.split("_")[1], "method": lab,
                             **{f"err_{q}": h[q] - v["ref"][q] for q in K}})
    print(f"  {variant:16s} fold {k:2d}: {time.time() - t0:.0f} s", flush=True)
    return ([{**r, "variant": variant, "fold": k} for r in rows], [{**r, "variant": variant} for r in thetas])


def part_cv():
    L = vitaldb_lookups()
    W, WL = A.wearable_inputs(), wearable_lookups()
    segs = load_cohort(NOISY)
    names = np.array([s.name for s in segs])
    fold_of, folds = {}, []
    for k, (tr, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
        fold_of.update({segs[i].subject: k for i in te})
        folds.append((names[tr], names[te]))
    strict = dev_table()
    strict["model_fold"] = strict.subject.map(fold_of).fillna(-1).astype(int)
    variants = os.environ.get("EXT_VARIANTS", ",".join(VARIANTS)).split(",")
    jobs = []
    for v in variants:
        for k in range(-1, 5):
            tr, te = (names, []) if k < 0 else folds[k]
            jobs.append((v, k, tr, te, strict[strict.model_fold == k], L, W if k < 0 else None, WL if k < 0 else None))
    res = Parallel(n_jobs=JOBS)(delayed(cv_job)(*j) for j in jobs)
    pd.DataFrame(sum((r[0] for r in res), [])).to_csv(OUT / f"errors_cv{TAG}.csv", index=False)
    pd.DataFrame(sum((r[1] for r in res), [])).to_csv(OUT / f"theta_strict{TAG}.csv", index=False)
    report()


def wearable_job(variant, subj, W, WL):
    kappa, refs = WVARIANTS[variant]
    table = noisy_runs_table([v["seg"] for k, v in W.items() if k.split("_")[0] != subj])
    if refs:
        table = add_ref_columns(table, {k: WL[k] for k in W if k.split("_")[0] != subj}, refs)
    m = ExtFilter(kappa=kappa, refs=refs).fit(table)
    rows = []
    for rec in (k for k in W if k.split("_")[0] == subj):
        v = W[rec]
        mb = bound(m, lookup_for(WL[rec], refs))
        for lab, h in three_ways(mb, v["t"], valid=v["valid"]).items():
            rows.append({"data": "wearable loso", "unit": rec, "group": rec.split("_")[1], "method": lab,
                         "variant": variant, **{f"err_{q}": h[q] - v["ref"][q] for q in K},
                         **({"kappa_learned": m.net.kmax * np.tanh(mb.theta(v["seg"].ppg_times_s)[5])} if kappa else {})})
    return rows


def part_wearable():
    W, WL = A.wearable_inputs(), wearable_lookups()
    subs = sorted({k.split("_")[0] for k in W}, key=lambda s: int(s[1:]))
    variants = os.environ.get("EXT_WVARIANTS", ",".join(WVARIANTS)).split(",")
    res = Parallel(n_jobs=JOBS)(delayed(wearable_job)(v, s, W, WL) for v in variants for s in subs)
    pd.DataFrame(sum(res, [])).to_csv(OUT / f"errors_wearable{TAG}.csv", index=False)
    report()


def report():
    from scipy.stats import wilcoxon

    parts = [pd.read_csv(p) for p in sorted(OUT.glob("errors_cv*.csv")) + sorted(OUT.glob("errors_wearable*.csv"))]
    if not parts:
        return
    d = pd.concat(parts, ignore_index=True)
    pd.set_option("display.width", 250, "display.float_format", "{:.2f}".format)
    for (data, method), x in d.groupby(["data", "method"]):
        if method == "G^1/2 beats":
            continue
        stat = np.nanmean if data == "strict" else np.nanmedian
        x = x[~x.group.isin(["ectopy", "irregular"])] if data == "less strict" else x
        t = x.assign(a=x.err_rmssd_ms.abs()).pivot_table(index="variant", columns="group", values="a", aggfunc=stat)
        for q in ("sdnn_ms", "hf_power_ms2", "lf_hf_ratio"):
            t[q] = x.assign(a=x[f"err_{q}"].abs()).groupby("variant").a.agg(stat)
        t["rmssd_bias"] = x.groupby("variant").err_rmssd_ms.median()
        P = x.pivot_table(index="unit", columns="variant", values="err_rmssd_ms").abs()
        t["p_vs_linear"] = {v: (wilcoxon(*P[["linear", v]].dropna().to_numpy().T).pvalue
                                if v != "linear" and v in P else np.nan) for v in t.index}
        print(f"\n== {data} / {method}: {'mean' if data == 'strict' else 'median'} |RMSSD error| by group, other indices")
        print(t.to_string())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    parts = sys.argv[1:] or ["diag", "cv", "wearable"]
    for p in parts:
        {"diag": part_diag, "cv": part_cv, "wearable": part_wearable, "report": report}[p]()
