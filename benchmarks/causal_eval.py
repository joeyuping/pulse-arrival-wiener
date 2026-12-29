#!/usr/bin/env python3
"""Causal theory filter with built-in event / irregular-rhythm detection (causal_theory.py): end-to-end evaluation.

VitalDB less strict cohort, all detected beats (as vitaldb_cv_e2e.py), held-out fold models (seed 42):
    reference reliability   R peaks from the library detector (NeuroKit) checked against Pan-Tompkins and Elgendi
                            (fiducial offset removed, 50 ms tolerance): reliable if >= 95 % of its beats are confirmed
                            by either and it has >= 95 % of the beats both others agree on (detector misfires, e.g. on
                            pacing spikes or tall T waves, create fake RR alternation that looks like ectopy)
    ECG ectopic beat        QRS template r < 0.85, or its preceding RR interval NN-edited and shorter than the local
                            median (premature); PPG beats are mapped to ECG beats by the PTT pairing (evaluation only)
    HRV variants            fft_post     theory filter, FFT form, posterior HRV (vitaldb_cv_e2e.py)
                            causal       causal Kalman form, lag 3, posterior HRV, detection off
                            causal_det   detection on (events imputed)
                            causal_det_fb  + fallback: windows with >= 50 % of beats in irregular mode report raw PPG
                                         HRV with NN editing instead
Wearable dataset (pleth_2, end to end): same variants, VitalDB model and wearable leave-one-subject-out models, to
check false events and irregular-mode alarms during motion.

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper python benchmarks/causal_eval.py
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from causal_theory import CausalTheory, hrv_from_runs
from devmodels import NOISY, RESULTS
from ppg2ecg.dataset import load_cohort, load_segment
from ppg2ecg.detection import match_ppg_to_ecg
from ppg2ecg.hrv import hrv_metrics
from ppg2ecg.pipeline import correct_beat_times
from structured_posterior import pieces
from structured_v2 import StructuredV2
from vitaldb_cv_e2e import CV, OUT as E2E, Zero, detections, nn_edit

OUT = RESULTS / "causal_theory"
JOBS = int(os.environ.get("CE_JOBS", os.environ.get("PPG2ECG_JOBS", str(os.cpu_count()))))
PARTS = os.environ.get("CE_PARTS", "vitaldb,wearable")
VARIANTS = {"causal": dict(detect=False), "causal_det": dict(detect=True, nis_mode="abs"),
            "causal_det_ev": dict(detect=True, nis_mode="off"), "causal_det_rel": dict(detect=True, nis_mode="rel")}
FB_VARIANT = os.environ.get("CE_FB", "causal_det_rel")


def r_second(name, method="pantompkins1985"):
    cache = OUT / "r2" / f"{name}_{method}.npy"
    if cache.exists():
        return np.load(cache)
    import neurokit2 as nk
    seg = load_segment(NOISY / f"{name}.npz", load_waveforms=True)
    try:
        c = nk.ecg_clean(np.nan_to_num(seg.ecg), sampling_rate=seg.fs, method=method)
        r = np.asarray(nk.ecg_peaks(c, sampling_rate=seg.fs, method=method)[1]["ECG_R_Peaks"], int)
    except Exception:
        r = np.array([], int)
    np.save(cache, r)
    return r


def reliability(R, name, fs):
    """Three-detector check of the reference R peaks (NeuroKit = R; Pan-Tompkins, Elgendi):
    min(share of R confirmed by either other detector, share of beats found by both others that R also has)."""
    A, B = r_second(name, "pantompkins1985"), r_second(name, "elgendi2010")
    tol = 0.05 * fs
    if len(R) == 0:
        return 0.0
    conf = np.mean(np.maximum(hits(R, A, tol), hits(R, B, tol)))
    both = A[hits(A, B, tol)] if len(A) and len(B) else A
    miss = np.mean(hits(both, R, tol)) if len(both) else 1.0
    return float(min(conf, miss))


def hits(a, b, tol):
    """Per element of a: matched by b within tol after removing the median fiducial offset."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros(len(a), bool)

    def nearest(x):
        j = np.clip(np.searchsorted(b, x), 1, len(b) - 1)
        return np.where(np.abs(b[j] - x) < np.abs(b[j - 1] - x), b[j], b[j - 1]) - x
    off = np.median(nearest(a))
    return np.abs(nearest(a + off)) <= tol


def agreement(a, b, tol):
    if len(a) == 0 or len(b) == 0:
        return 0.0
    def nearest(x):
        j = np.clip(np.searchsorted(b, x), 1, len(b) - 1)
        return np.where(np.abs(b[j] - x) < np.abs(b[j - 1] - x), b[j], b[j - 1]) - x
    off = np.median(nearest(a))                       # detectors mark different QRS fiducials: remove the offset
    return float(np.mean(np.abs(nearest(a + off)) <= tol))


def ecg_labels(R, C, fs):
    rr = np.diff(R) / fs * 1000
    nn = nn_edit(rr)
    odd = ~(np.nan_to_num(C, nan=0.0) >= 0.85)
    nnm = nn.copy()
    nnm[odd[1:] | odd[:-1]] = np.nan
    med = pd.Series(rr).rolling(11, center=True, min_periods=3).median().to_numpy()
    premature = np.r_[False, ~np.isfinite(nn) & (rr < med)]
    return nnm, odd | premature


def run_filter(ct, t):
    res, idx = [], []
    for ii in pieces(t):
        res.append(ct.run(t[ii]))
        idx.append(ii)
    return res, idx


def raw_nn_hrv(t):
    ibi = correct_beat_times(Zero(), t, post="none").final_ibi_ms
    h = hrv_metrics(t[1:], nn_edit(ibi), frequency=False)
    return {k: h.get(k, np.nan) for k in ("rmssd_ms", "sdnn_ms", "mean_hr_bpm")}


def score_window(name, model):
    fs, R, P, C = detections(name)
    if len(R) < 60 or len(P) < 60:
        return None, None
    rel = reliability(R, name, fs)
    nnm, ect = ecg_labels(R, C, fs)
    ref = hrv_metrics(R[1:] / fs, nnm, frequency=False)
    t = P / fs
    info = {"segment": name, "agree": rel, "pct_edited": 100 * np.mean(~np.isfinite(nnm)),
            "pct_ectopic": 100 * np.mean(ect), "ref_rmssd": ref["rmssd_ms"], "ref_sdnn": ref["sdnn_ms"]}
    rows, beats = [], []
    raw = raw_nn_hrv(t)
    pairs = match_ppg_to_ecg(R, P, fs)
    e_of_p = {p: np.searchsorted(R, r) for r, p in pairs}
    for v, kw in VARIANTS.items():
        res, idx = run_filter(CausalTheory(model, **kw), t)
        h = hrv_from_runs(res)
        ev = np.concatenate([r["event"] for r in res]) if res else np.array([], bool)
        irr = np.concatenate([r["irregular"] for r in res]) if res else np.array([], bool)
        stats = {"event_pct": 100 * ev.mean() if len(ev) else np.nan, "irr_pct": 100 * irr.mean() if len(irr) else np.nan}
        rows.append({**info, "variant": v, **stats, **{f"got_{k}": h[k] for k in ("rmssd_ms", "sdnn_ms")}})
        if v == FB_VARIANT:
            fb = raw if stats["irr_pct"] >= 50 else h
            rows.append({**info, "variant": "causal_det_fb", **stats, "got_rmssd_ms": fb["rmssd_ms"], "got_sdnn_ms": fb["sdnn_ms"]})
            for r, ii in zip(res, idx):
                for b, (e_flag, i_flag) in enumerate(zip(r["event"], r["irregular"])):
                    p = P[ii[b]]
                    if p in e_of_p:
                        beats.append((name, bool(e_flag), bool(i_flag), bool(ect[e_of_p[p]])))
    rows.append({**info, "variant": "raw_nn", "got_rmssd_ms": raw["rmssd_ms"], "got_sdnn_ms": raw["sdnn_ms"]})
    return rows, beats


def part_vitaldb():
    (OUT / "r2").mkdir(parents=True, exist_ok=True)
    segs = load_cohort(NOISY)
    folds = np.zeros(len(segs), int)
    for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
        folds[te] = k
    names = [s.name for s in segs]
    t0 = time.time()
    Parallel(n_jobs=JOBS)(delayed(r_second)(n, m) for n in names for m in ("pantompkins1985", "elgendi2010"))
    print(f"  second R detector done ({time.time() - t0:.0f} s)", flush=True)

    def fold_job(k):
        import torch
        torch.set_num_threads(1)
        m = StructuredV2.load(CV / f"f{k}_structured_s42.pt")
        rows, beats = [], []
        for n, f in zip(names, folds):
            if f == k:
                r, b = score_window(n, m)
                if r:
                    rows += r
                    beats += b
        return rows, beats

    parts = Parallel(n_jobs=JOBS)(delayed(fold_job)(k) for k in range(5))
    d = pd.DataFrame([r for p in parts for r in p[0]])
    b = pd.DataFrame([x for p in parts for x in p[1]], columns=["segment", "event", "irregular", "ecg_ectopic"])
    d.to_csv(OUT / "vitaldb_by_window.csv", index=False)
    b.to_csv(OUT / "vitaldb_beats.csv", index=False)
    print(f"  vitaldb scored ({time.time() - t0:.0f} s)", flush=True)


def report_vitaldb():
    d = pd.read_csv(OUT / "vitaldb_by_window.csv")
    b = pd.read_csv(OUT / "vitaldb_beats.csv")
    fft = pd.read_csv(E2E / "by_window.csv")
    fft = fft[(fft.reference == "nn_morph") & (fft.output == "as_is") & (fft.stage == "structured_post") & (fft.seed == "42")]
    w = d.drop_duplicates("segment").set_index("segment")
    fftw = w.assign(variant="fft_post", got_rmssd_ms=w.ref_rmssd + fft.set_index("segment").err_rmssd_ms.reindex(w.index))
    d = pd.concat([d, fftw.reset_index()], ignore_index=True)
    d["abs_err"] = (d.got_rmssd_ms - d.ref_rmssd).abs()
    d["err"] = d.got_rmssd_ms - d.ref_rmssd
    d["rhythm"] = pd.cut(d.pct_edited, [-1, 5, 20, 101], labels=["sinus", "ectopy", "irregular"])
    d["reliable"] = d.agree >= 0.95
    pd.set_option("display.width", 220, "display.float_format", "{:.2f}".format)
    print(f"\nwindows {w.shape[0]}; reliable ECG reference (detectors agree >= 95 %): {int((w.agree >= .95).sum())}")
    print(pd.crosstab(pd.cut(w.pct_edited, [-1, 5, 20, 101], labels=["sinus", "ectopy", "irregular"]), w.agree >= .95,
                      colnames=["reliable"]).to_string())
    order = ["raw_nn", "fft_post", "causal", "causal_det", "causal_det_ev", "causal_det_rel", "causal_det_fb"]
    for rel in (True, None):
        x = d if rel is None else d[d.reliable]
        t = x.groupby(["variant", "rhythm"], observed=True).abs_err.mean().unstack()
        t["all"] = x.groupby("variant").abs_err.mean()
        t["signed_median"] = x.groupby("variant").err.median()
        print(f"\n== RMSSD |error| (ms) vs NN-edited ECG, {'reliable reference only' if rel else 'all windows'}")
        print(t.reindex(order).to_string())
    x = d[d.reliable]
    a = x[x.variant == "causal_det_fb"].set_index("segment").abs_err
    for other in ("fft_post", "causal", "causal_det", "causal_det_ev", "causal_det_rel"):
        bb = x[x.variant == other].set_index("segment").abs_err
        j = pd.concat([a.rename("a"), bb.rename("b")], axis=1).dropna()
        print(f"  causal_det_fb vs {other:10s}: {j.a.mean():.2f} vs {j.b.mean():.2f}, p={wilcoxon(j.a, j.b).pvalue:.2g}")
    # detection
    ww = d[(d.variant == "causal_det") & d.reliable].set_index("segment")
    print("\n== window-level detection (reliable windows)")
    for lab, y in (("ectopy or irregular", ww.pct_edited >= 5), ("irregular", ww.pct_edited >= 20)):
        for s in ("event_pct", "irr_pct"):
            print(f"  AUC {s:9s} for {lab:20s}: {roc_auc_score(y, ww[s].fillna(0)):.3f}")
        for thr in (25, 50):
            f = ww.irr_pct >= thr
            print(f"  irregular mode >= {thr}% of beats: flags {f.mean():.1%} of windows; irregular caught "
              f"{f[ww.pct_edited >= 20].mean():.0%}, ectopy {f[(ww.pct_edited >= 5) & (ww.pct_edited < 20)].mean():.0%}, "
              f"sinus {f[ww.pct_edited < 5].mean():.1%}")
    bb = b[b.segment.isin(ww.index)]
    bs = bb[bb.segment.map(ww.pct_edited) < 20]
    print("\n== beat-level event detection (reliable, non-irregular windows)")
    print(f"  ECG ectopic beats {int(bs.ecg_ectopic.sum())} of {len(bs)}; sensitivity {bs.event[bs.ecg_ectopic].mean():.1%}; "
          f"PPV {bs.ecg_ectopic[bs.event].mean():.1%}; false events per 1000 normal beats "
          f"{1000 * bs.event[~bs.ecg_ectopic].mean():.1f}; flagged event or irregular sensitivity "
          f"{(bs.event | bs.irregular)[bs.ecg_ectopic].mean():.1%}")


def part_wearable():
    from ptt_to_vitaldb import PTT
    import wfdb
    recs = pd.read_pickle(RESULTS / "structured_posterior" / "wearable_inputs_v2.pkl")
    models = {"vitaldb": StructuredV2.load(CV / "all_structured_s42.pt")}
    rows = []
    for rec, v in recs.items():
        s = rec.split("_")[0]
        ms = {**models, "wearable": StructuredV2.load(RESULTS / "structured_posterior" / "models" / f"loso_wearable_{s}.pt")}
        R, fs = v["R"], v["fs"]
        ref = hrv_metrics(R[1:] / fs, nn_edit(np.diff(R) / fs * 1000), frequency=False)
        t = v["t"]["pleth2"]
        for setting, m in ms.items():
            for var, kw in VARIANTS.items():
                res, _ = run_filter(CausalTheory(m, **kw), t)
                if not res:
                    continue
                h = hrv_from_runs(res)
                ev = np.concatenate([r["event"] for r in res])
                irr = np.concatenate([r["irregular"] for r in res])
                rows.append({"record": rec, "activity": rec.split("_")[1], "setting": setting, "variant": var,
                             "err": h["rmssd_ms"] - ref["rmssd_ms"], "abs_err": abs(h["rmssd_ms"] - ref["rmssd_ms"]),
                             "event_pct": 100 * ev.mean(), "irr_pct": 100 * irr.mean()})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "wearable_by_record.csv", index=False)
    pd.set_option("display.width", 220, "display.float_format", "{:.2f}".format)
    print("\n== wearable end to end (pleth_2), causal theory filter: median over records")
    print(d.groupby(["setting", "variant", "activity"]).agg(abs=("abs_err", "median"), signed=("err", "median"),
                                                            events=("event_pct", "median"), irregular=("irr_pct", "median"))
          .unstack("activity").to_string())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if "vitaldb" in PARTS:
        part_vitaldb()
        report_vitaldb()
    if "wearable" in PARTS:
        part_wearable()


if __name__ == "__main__":
    main()
