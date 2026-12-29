#!/usr/bin/env python3
"""Less strict VitalDB cohort, scored end to end against an NN-edited ECG reference (no matched beat stream).

The matched-stream evaluation (vitaldb_cv.py) keeps only ECG-PPG beat pairs; in arrhythmic windows beats fail to
pair every few beats, the stream splits into < 30-beat pieces and most of the window is discarded (selection
bias; noisy_windows_raw.py). Here, as on a device and as for the wearable dataset:

    reference   all R peaks detected on the raw ECG (detect_ecg_r) -> RR intervals -> NN editing: an interval is
                excluded if outside 300-2000 ms or > 20 % away from the median of the surrounding 11 intervals
                (the classic 20 % rule; no adaptive threshold, so ectopy and AF are edited, not absorbed);
                successive differences never span an excluded interval.
                "nn_morph" (primary) additionally excludes both intervals around every beat whose QRS does not match
                the window's median QRS template (Pearson r < 0.85 on the 5-30 Hz band, +-60 ms around R: ventricular
                ectopy and noisy beats; the 20 % rule alone misses regular bigeminy, whose alternation never
                departs far from the rolling median).
                For comparison: "rr_clean", the artifact cleaner used so far (adaptive threshold)
    rhythm      % of RR intervals edited in nn_morph: sinus < 5 %, ectopy 5-20 %, irregular >= 20 %
    test        all PPG peaks detected on the raw PPG (polarity by the skewness rule, PPG only) -> pipeline
                (gap split, correction per run, IBI cleaning) -> HRV; models are the held-out fold models of
                vitaldb_cv.py (patient-level 5-fold CV, 3 seeds); theory filter HRV also by the posterior formula
    output      "as_is": the pipeline output; "nn": the same 20 % NN editing applied to the PPG output IBIs
                (PPG-only; what an HRV package would do)

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper python benchmarks/vitaldb_cv_e2e.py
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.model_selection import GroupKFold

from adaptive_learned import LearnedAdaptiveModel
from devmodels import NOISY, RESULTS
from ppg2ecg.dataset import load_cohort, load_segment
from ppg2ecg.detection import detect_ecg_r, detect_ppg_peaks
from ppg2ecg.hrv import hrv_metrics
from ppg2ecg.ibi import clean_ibi, clean_ibi_nan
from ppg2ecg.model import load_model
from ppg2ecg.pipeline import correct_beat_times
from ppg_polarity import decide
from structured_posterior import pieces, pooled
from structured_v2 import StructuredV2

OUT = RESULTS / "vitaldb_cv_e2e"
CV = RESULTS / "vitaldb_cv" / "models"
KINDS = ("calibrated", "adaptive_learned", "cnn", "structured")
SEEDS = (42, 1, 2)
JOBS = int(os.environ.get("E2E_JOBS", os.environ.get("PPG2ECG_JOBS", str(os.cpu_count()))))
METRICS = ("rmssd_ms", "sdnn_ms", "mean_hr_bpm")
RHYTHM_BINS, RHYTHM_LABELS = [-1, 5, 20, 101], ["sinus (<5% edited)", "ectopy (5-20%)", "irregular (>=20%)"]


class Zero:
    def predict_deviation(self, t):
        return np.zeros(len(t))


def nn_edit(ibi, tol=0.20, tol_lo=0.10, nsig=4.0, k=11, k_scale=91):
    """NaN for intervals outside 300-2000 ms, > tol from the centred k-interval median, or > tol_lo from it
    and > nsig robust local SDs (scale from the surrounding k_scale intervals; catches 10-20 % premature
    beats when the underlying variability is low, never flags dense irregularity such as AF)."""
    x = np.asarray(ibi, float).copy()
    ok = np.isfinite(x) & (x >= 300) & (x <= 2000)
    med = pd.Series(np.where(ok, x, np.nan)).rolling(k, center=True, min_periods=3).median().to_numpy()
    dev = np.abs(x - med)
    s = 1.4826 * pd.Series(np.where(ok, dev, np.nan)).rolling(k_scale, center=True, min_periods=11).median().to_numpy()
    with np.errstate(invalid="ignore"):
        bad = ~ok | (dev > tol * med) | ((dev > tol_lo * med) & (dev > nsig * s))
    x[bad] = np.nan
    return x


def qrs_corr(ecg, R, fs, half=0.06):
    """Pearson r of each beat's QRS (5-30 Hz, +-half s) with the window's median QRS template."""
    from ppg2ecg.detection import bandpass, fill_nans
    y = bandpass(fill_nans(np.asarray(ecg, float)), 5.0, 30.0, fs)
    h = int(half * fs)
    ok = (R - h >= 0) & (R + h < len(y))
    W = np.array([y[r - h: r + h] for r in R[ok]])
    r = np.full(len(R), np.nan)
    if len(W) < 10:
        return r
    tmpl = np.median(W, axis=0)
    Wc, tc = W - W.mean(1, keepdims=True), tmpl - tmpl.mean()
    r[ok] = (Wc @ tc) / (np.linalg.norm(Wc, axis=1) * np.linalg.norm(tc) + 1e-12)
    return r


def detections(name):
    cache = OUT / "detections" / f"{name}.npz"
    if cache.exists():
        z = np.load(cache)
        return float(z["fs"]), z["R"], z["P"], z["C"]
    seg = load_segment(NOISY / f"{name}.npz", load_waveforms=True)
    ppg = np.nan_to_num(seg.ppg, nan=float(np.nanmedian(seg.ppg)))
    R = detect_ecg_r(seg.ecg, seg.fs)
    P = detect_ppg_peaks(ppg, seg.fs, polarity=decide(ppg, seg.fs)["skew"])
    C = qrs_corr(seg.ecg, R, seg.fs)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, fs=seg.fs, R=R, P=P, C=C)
    return seg.fs, R, P, C


def load(kind, k, seed):
    p = CV / f"f{k}_{kind}_s{seed}.pt"
    return {"structured": StructuredV2.load, "adaptive_learned": LearnedAdaptiveModel.load}.get(kind, load_model)(p)


def hrv(t, ibi):
    h = hrv_metrics(t, ibi, frequency=False)
    return {m: h.get(m, np.nan) for m in METRICS}


def posterior_hrv(m, t, nn):
    ibis, ad, av = [], [], []
    for ii in pieces(t):
        cor, a_d, a_v = m.posterior_parts(t[ii])
        cor = clean_ibi(cor)
        ibis.append(nn_edit(cor) if nn else cor)
        ad.append(a_d)
        av.append(a_v)
    return pooled(ibis, ad, av) if ibis else {q: np.nan for q in METRICS}


def score_fold(k, names):
    import torch
    torch.set_num_threads(1)
    models = {(kind, s): load(kind, k, s) for kind in KINDS for s in SEEDS}
    rows = []
    for name in names:
        fs, R, P, C = detections(name)
        if len(R) < 60 or len(P) < 60:
            continue
        rr = np.diff(R) / fs * 1000
        nn = nn_edit(rr)
        odd = ~(np.nan_to_num(C, nan=0.0) >= 0.85)                   # beat with abnormal or unreadable QRS
        nnm = nn.copy()
        nnm[odd[1:] | odd[:-1]] = np.nan                           # both intervals touching that beat
        refs = {"nn_morph": hrv(R[1:] / fs, nnm), "nn": hrv(R[1:] / fs, nn),
                "rr_clean": hrv(R[1:] / fs, clean_ibi_nan(rr)[0])}
        info = {"segment": name, "fold": k, "pct_edited": 100 * np.mean(~np.isfinite(nnm)),
                "pct_edited_20": 100 * np.mean(~np.isfinite(nn)), "pct_odd_qrs": 100 * np.mean(odd),
                "n_r": len(R), "n_p": len(P), "ecg_rmssd_nnm": refs["nn_morph"]["rmssd_ms"],
                "ecg_rmssd_nn": refs["nn"]["rmssd_ms"], "ecg_rmssd_rr": refs["rr_clean"]["rmssd_ms"]}
        t = P / fs
        outs = []
        for stage, post in (("raw_ppg", "none"), ("clean_only", "clean"), ("median3_only", "median3")):
            ibi = correct_beat_times(Zero(), t, post=post).final_ibi_ms
            outs.append((stage, "-", {"as_is": hrv(t[1:], ibi), "nn": hrv(t[1:], nn_edit(ibi))}))
        for (kind, s), m in models.items():
            ibi = correct_beat_times(m, t, post="clean").final_ibi_ms
            outs.append((kind, s, {"as_is": hrv(t[1:], ibi), "nn": hrv(t[1:], nn_edit(ibi))}))
            if kind == "structured":
                outs.append(("structured_post", s, {v: posterior_hrv(m, t, v == "nn") for v in ("as_is", "nn")}))
        for stage, s, got in outs:
            for v, g in got.items():
                for rname, ref in refs.items():
                    row = {**info, "stage": stage, "seed": s, "output": v, "reference": rname}
                    for q in METRICS:
                        ok = np.isfinite(g.get(q, np.nan)) and np.isfinite(ref[q])
                        row[f"err_{q}"] = g[q] - ref[q] if ok else np.nan
                        row[f"abs_err_{q}"] = abs(g[q] - ref[q]) if ok else np.nan
                    rows.append(row)
    return rows


def main():
    (OUT / "detections").mkdir(parents=True, exist_ok=True)
    segs = load_cohort(NOISY)
    folds = np.zeros(len(segs), int)
    for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
        folds[te] = k
    t0 = time.time()
    names = [s.name for s in segs]
    Parallel(n_jobs=JOBS)(delayed(detections)(n) for n in names)
    print(f"  detections done ({time.time() - t0:.0f} s)", flush=True)
    chunks = [(k, c) for k in range(5) for c in np.array_split([n for n, f in zip(names, folds) if f == k],
                                                           max(1, -(-2 * JOBS // 5)))]
    parts = Parallel(n_jobs=JOBS)(delayed(score_fold)(k, list(c)) for k, c in chunks if len(c))
    d = pd.DataFrame([r for p in parts for r in p])
    d.to_csv(OUT / "by_window.csv", index=False)
    print(f"  scored ({time.time() - t0:.0f} s)", flush=True)
    report()


def report():
    d = pd.read_csv(OUT / "by_window.csv")
    d["rhythm"] = pd.cut(d.pct_edited, RHYTHM_BINS, labels=RHYTHM_LABELS)
    per = d.groupby(["reference", "output", "stage", "rhythm", "segment"], observed=True)[
        ["abs_err_rmssd_ms", "err_rmssd_ms", "abs_err_sdnn_ms", "abs_err_mean_hr_bpm"]].mean().reset_index()
    pd.set_option("display.width", 250, "display.float_format", "{:.2f}".format)
    w = d.drop_duplicates("segment")
    print(f"\nwindows {len(w)}: " + ", ".join(f"{k}: {v}" for k, v in
                                           pd.cut(w.pct_edited, RHYTHM_BINS, labels=RHYTHM_LABELS).value_counts().items()))
    print(f"median ECG RMSSD: NN + morphology {w.ecg_rmssd_nnm.median():.1f}, NN 20 % {w.ecg_rmssd_nn.median():.1f}, "
          f"RR artifact-cleaned {w.ecg_rmssd_rr.median():.1f} ms; median % odd QRS {w.pct_odd_qrs.median():.1f}")
    order = ["raw_ppg", "clean_only", "median3_only", "calibrated", "adaptive_learned", "cnn", "structured",
             "structured_post"]
    for ref in ("nn_morph", "nn", "rr_clean"):
        x = per[per.reference == ref]
        t = x.groupby(["output", "stage", "rhythm"], observed=True).abs_err_rmssd_ms.mean().unstack("rhythm")
        t["all"] = x.groupby(["output", "stage"]).abs_err_rmssd_ms.mean()
        t["signed_median_all"] = x.groupby(["output", "stage"]).err_rmssd_ms.median()
        t["sdnn_all"] = x.groupby(["output", "stage"]).abs_err_sdnn_ms.mean()
        t = t.reindex(order, level="stage")
        print(f"\n== RMSSD |error| (ms), mean over windows; reference: "
              f"{ref}")
        print(t.to_string())
    x = per[per.reference == "nn_morph"]
    print("\npaired Wilcoxon, reference NN + morphology, theory filter (posterior) vs others:")
    for out in ("as_is", "nn"):
        for sub, cond in (("all", None), ("sinus", "sinus (<5% edited)")):
            xx = x if cond is None else x[x.rhythm == cond]
            a = xx[(xx.output == out) & (xx.stage == "structured_post")].set_index("segment").abs_err_rmssd_ms
            for other in ("calibrated", "adaptive_learned", "cnn", "median3_only"):
                b = xx[(xx.output == out) & (xx.stage == other)].set_index("segment").abs_err_rmssd_ms
                j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
                print(f"  {out:6s} {sub:6s} vs {other:17s} n={len(j)}  {j.a.mean():.2f} vs {j.b.mean():.2f}  "
                      f"p={wilcoxon(j.a, j.b).pvalue:.2g}  better {100 * np.mean(j.a < j.b):.0f}%")


if __name__ == "__main__":
    main()
