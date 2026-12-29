#!/usr/bin/env python3
"""Waveform validity gate (ppg2ecg.quality): calibration and tests.

1 calibrate   acceptance ranges from clean recordings only: 40 VitalDB windows (sinus, ECG reference reliable,
              < 2 % NN-edited; fold 0-1 patients). Each feature's bound is its q-th percentile (lower bounds) or
              (1-q)-th (upper bounds) on these segments, q chosen so >= 97 % of calibration segments pass all rules.
2 negatives   segments that are not PPG/ECG must be rejected: synthetic noise (white, pink, brown, band-limited
              0.5-8, 0.7-3, 1-2, 1-3 Hz), clipped noise, flat line + small noise; real non-PPG signals: the wearable
              dataset's accelerometer axes, ECG fed as PPG, PPG fed as ECG.
3 positives   clean held-out VitalDB windows (40, other folds) and the wearable dataset at rest (pleth_2, all 22).
4 SNR sweep   clean VitalDB PPG + noise at SNR 20 ... -10 dB: share of segments accepted.
5 injection   20 held-out clean VitalDB windows with 30 % of the time replaced by noise blocks (10-30 s); theory filter
              (held-out fold model, posterior HRV) RMSSD error vs the NN-edited ECG, without and with the gate.
6 wearable    real motion: acceptance by activity; per segment, the share of PPG peaks that pair with an annotated R
              peak at a consistent delay (|delay - median| < 60 ms; ECG used only to evaluate), accepted vs
              rejected segments; theory filter RMSSD error without and with the gate.

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper python benchmarks/quality_eval.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from devmodels import NOISY, RESULTS
from ppg2ecg import quality as Q
from ppg2ecg.dataset import load_segment
from ppg2ecg.detection import bandpass, detect_ecg_r, detect_ppg_peaks
from ppg2ecg.hrv import hrv_metrics
from ppg_polarity import decide
from structured_posterior import posterior
from structured_v2 import StructuredV2
from vitaldb_cv_e2e import CV, detections, nn_edit

OUT = RESULTS / "quality"
FS = 500.0
JOBS = int(os.environ.get("QE_JOBS", os.environ.get("PPG2ECG_JOBS", str(os.cpu_count()))))
PPG_F = ["tmpl_corr", "ac_peak", "hr_agree", "spec_conc", "harm_ratio", "duty", "clip_frac", "ibi_cv"]
# sanity limits: a calibrated bound is never stricter than these (very clean calibration data would otherwise
# produce absurd bounds, e.g. a rate agreement within 1 %)
FLOOR = {"tmpl_corr": 0.90, "ac_peak": 0.30, "spec_conc": 0.30, "harm_ratio": 0.02, "duty": 0.15, "kurt": 3.0}
CEIL = {"hr_agree": 0.15, "clip_frac": 0.05, "ibi_cv": 0.25}
ECG_F = ["tmpl_corr", "kurt", "ac_peak", "hr_agree", "clip_frac"]
UPPER = {"hr_agree", "clip_frac", "ibi_cv"}


def orient(ppg):
    ppg = np.nan_to_num(ppg, nan=float(np.nanmedian(ppg)))
    return ppg if decide(ppg, FS)["skew"] == "as_recorded" else -ppg


def ppg_feats(x, fs=FS):
    pk = detect_ppg_peaks(x, fs, polarity="as_recorded")
    return Q.ppg_sqi(x, fs, pk), pk


def ecg_feats(x, fs=FS):
    r = detect_ecg_r(x, fs)
    return Q.ecg_sqi(x, fs, r), r


def noise(kind, n, rng):
    w = rng.normal(size=n)
    return {"white": w, "pink": bandpass(w, 0.05, 40, FS) + np.cumsum(rng.normal(size=n)) * 0.02,
            "brown": np.cumsum(w), "bp0.5-8": bandpass(w, 0.5, 8, FS), "bp0.7-3": bandpass(w, 0.7, 3, FS),
            "bp1-2": bandpass(w, 1, 2, FS), "bp1-3": bandpass(w, 1, 3, FS),
            "clipped": np.clip(bandpass(w, 0.5, 8, FS) * 5, -1, 1), "flat": 0.01 * w}[kind]


def windows():
    d = pd.read_csv(RESULTS / "causal_theory" / "vitaldb_by_window.csv").drop_duplicates("segment")
    from sklearn.model_selection import GroupKFold
    from ppg2ecg.dataset import load_cohort
    segs = load_cohort(NOISY)
    folds = np.zeros(len(segs), int)
    for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
        folds[te] = k
    fold = {s.name: f for s, f in zip(segs, folds)}
    clean = d[(d.agree >= 0.99) & (d.pct_edited < 2)].segment
    clean = clean.sample(frac=1, random_state=0)
    cal = [n for n in clean if fold[n] in (0, 1)][:40]
    test = [n for n in clean if fold[n] in (2, 3, 4)][:40]
    inj = [n for n in clean if fold[n] in (2, 3, 4)][40:60]
    return cal, test, inj, fold


def vitaldb_feats(name):
    s = load_segment(NOISY / f"{name}.npz", load_waveforms=True)
    x = orient(s.ppg)
    return ppg_feats(x)[0].assign(src=name), ecg_feats(s.ecg)[0].assign(src=name)


def calibrate(P, E, target=0.97):
    rules = {}
    for feats, X, name in ((PPG_F, P, "ppg"), (ECG_F, E, "ecg")):
        for q in np.arange(0.0, 0.031, 0.0025):
            r = {f: ((None, max(float(X[f].quantile(1 - q)), CEIL[f])) if f in UPPER
                     else (min(float(X[f].quantile(q)), FLOOR[f]), None)) for f in feats}
            if Q.valid_segments(X, r).mean() >= target:
                best = r
            else:
                break
        rules[name] = best
    return rules


def accept_rate(X, rules):
    return float(Q.valid_segments(X, rules).mean()) if len(X) else np.nan


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    cal, test, inj, fold = windows()
    # 1 calibrate
    F = Parallel(n_jobs=JOBS)(delayed(vitaldb_feats)(n) for n in cal)
    P, E = pd.concat([f[0] for f in F]), pd.concat([f[1] for f in F])
    rules = calibrate(P.dropna(subset=PPG_F), E.dropna(subset=ECG_F))
    json.dump(rules, open(OUT / "rules.json", "w"), indent=1)
    print("calibrated rules:", json.dumps(rules, indent=1))
    rows = []
    # 2 negatives
    n = int(120 * FS)
    for kind in ("white", "pink", "brown", "bp0.5-8", "bp0.7-3", "bp1-2", "bp1-3", "clipped", "flat"):
        for _ in range(4):
            x = noise(kind, n, rng)
            rows.append({"test": "negative", "src": kind, "as": "ppg", "accept": accept_rate(ppg_feats(x)[0], rules["ppg"])})
            rows.append({"test": "negative", "src": kind, "as": "ecg", "accept": accept_rate(ecg_feats(x)[0], rules["ecg"])})
    import wfdb
    from ptt_to_vitaldb import PTT
    recs = [ln.strip() for ln in open(PTT / "RECORDS") if ln.strip() and ln.strip() != "s13_walk"]
    for rec in recs:
        r = wfdb.rdrecord(str(PTT / rec))
        for ax in ("a_x", "a_y", "a_z"):
            x = r.p_signal[:, r.sig_name.index(ax)]
            rows.append({"test": "negative", "src": f"accelerometer ({rec.split('_')[1]})", "as": "ppg",
                         "accept": accept_rate(ppg_feats(orient(x))[0], rules["ppg"])})
    for name in test[:20]:
        s = load_segment(NOISY / f"{name}.npz", load_waveforms=True)
        rows.append({"test": "negative", "src": "ECG fed as PPG", "as": "ppg",
                     "accept": accept_rate(ppg_feats(orient(s.ecg))[0], rules["ppg"])})
        rows.append({"test": "negative", "src": "PPG fed as ECG", "as": "ecg",
                     "accept": accept_rate(ecg_feats(np.nan_to_num(s.ppg))[0], rules["ecg"])})
    # 3 positives
    F = Parallel(n_jobs=JOBS)(delayed(vitaldb_feats)(n) for n in test)
    for p, e in F:
        rows.append({"test": "positive", "src": "VitalDB clean (held out)", "as": "ppg", "accept": accept_rate(p, rules["ppg"])})
        rows.append({"test": "positive", "src": "VitalDB clean (held out)", "as": "ecg", "accept": accept_rate(e, rules["ecg"])})
    wrows = []
    for rec in recs:
        r = wfdb.rdrecord(str(PTT / rec))
        R = np.asarray(wfdb.rdann(str(PTT / rec), "atr").sample, int)
        x = -r.p_signal[:, r.sig_name.index("pleth_2")]
        X, pk = ppg_feats(x)
        ok = Q.valid_segments(X, rules["ppg"])
        act = rec.split("_")[1]
        if act == "sit":
            rows.append({"test": "positive", "src": "wearable at rest", "as": "ppg", "accept": float(ok.mean())})
        E2 = Q.ecg_sqi(r.p_signal[:, r.sig_name.index("ecg")], FS, R)
        rows.append({"test": "wearable", "src": f"ECG {act}", "as": "ecg", "accept": accept_rate(E2, rules["ecg"])})
        # agreement of PPG peaks with ECG per segment
        delays = []
        for p in pk:
            j = np.searchsorted(R, p) - 1
            delays.append((p - R[j]) / FS if j >= 0 else np.nan)
        delays = np.array(delays)
        med = np.nanmedian(delays[(delays > 0.1) & (delays < 0.6)])
        good_pk = np.abs(delays - med) < 0.06
        for (s, e), a in zip(X[["start", "end"]].to_numpy(), ok):
            m = (pk >= s) & (pk < e)
            wrows.append({"record": rec, "activity": act, "accepted": bool(a),
                          "ppg_ecg_consistent": float(good_pk[m].mean()) if m.any() else np.nan})
        wrows_h = wearable_hrv(rec, act, pk, ok, X, R)
        rows += wrows_h
    W = pd.DataFrame(wrows)
    W.to_csv(OUT / "wearable_segments.csv", index=False)
    # 4 SNR sweep
    for name in test[:15]:
        s = load_segment(NOISY / f"{name}.npz", load_waveforms=True)
        x = orient(s.ppg)
        xb = bandpass(x, 0.5, 8, FS)
        for snr in (20, 10, 5, 0, -5, -10):
            for kind in ("white", "bp0.5-8"):
                nz = noise(kind, len(x), rng)
                nz = bandpass(nz, 0.5, 8, FS) if kind == "white" else nz
                nz = nz / np.std(nz) * np.std(xb) * 10 ** (-snr / 20)
                rows.append({"test": "snr", "src": f"{kind} {snr:+d} dB", "as": "ppg", "snr": snr, "kind": kind,
                             "accept": accept_rate(ppg_feats(x + nz)[0], rules["ppg"])})
    # 5 injection
    for name in inj:
        rows += injection(name, fold[name], rules, rng)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "results.csv", index=False)
    report()


def wearable_hrv(rec, act, pk, ok, X, R):
    s = rec.split("_")[0]
    out = []
    ref = hrv_metrics(R[1:] / FS, nn_edit(np.diff(R) / FS * 1000), frequency=False)["rmssd_ms"]
    valid = Q.beat_validity(pk, X, ok)
    for setting, path in (("vitaldb", CV / "all_structured_s42.pt"),
                          ("wearable", RESULTS / "structured_posterior" / "models" / f"loso_wearable_{s}.pt")):
        m = StructuredV2.load(path)
        for gate, p in (("no gate", pk), ("gate", pk[valid])):
            got = posterior(m, p / FS)["rmssd_ms"] if len(p) > 40 else np.nan
            out.append({"test": "wearable_hrv", "src": act, "setting": setting, "gate": gate, "record": rec,
                        "err": got - ref, "abs": abs(got - ref), "beats_kept": len(p) / max(len(pk), 1)})
    return out


def injection(name, k, rules, rng):
    s = load_segment(NOISY / f"{name}.npz", load_waveforms=True)
    fs_, R, _, C = detections(name)
    x = orient(s.ppg)
    sd = np.std(bandpass(x, 0.5, 8, FS))
    y = x.copy()
    n, covered = len(x), 0
    mask = np.zeros(n, bool)
    while covered < 0.3 * n:
        L = int(rng.uniform(10, 30) * FS)
        a = int(rng.uniform(0, n - L))
        kind = rng.choice(["white", "bp0.5-8", "pink"])
        nz = noise(kind, L, rng)
        y[a:a + L] = np.median(x) + nz / np.std(nz) * sd * 2
        covered += int((~mask[a:a + L]).sum())
        mask[a:a + L] = True
    rr = np.diff(R) / FS * 1000
    ref = hrv_metrics(R[1:] / FS, nn_edit(rr), frequency=False)["rmssd_ms"]
    m = StructuredV2.load(CV / f"f{k}_structured_s42.pt")
    out = []
    pk_clean = detect_ppg_peaks(x, FS, polarity="as_recorded")
    X, pk = ppg_feats(y)
    ok = Q.valid_segments(X, rules["ppg"])
    valid = Q.beat_validity(pk, X, ok)
    in_noise = mask[pk]
    for label, p in (("clean signal", pk_clean), ("30 % noise, no gate", pk), ("30 % noise, gate", pk[valid])):
        got = posterior(m, p / FS)["rmssd_ms"] if len(p) > 40 else np.nan
        out.append({"test": "injection", "src": label, "abs": abs(got - ref), "err": got - ref,
                    "noise_beats_kept": float(valid[in_noise].mean()) if label.endswith("gate") and in_noise.any() else np.nan,
                    "clean_beats_kept": float(valid[~in_noise].mean()) if label.endswith("gate") else np.nan})
    return out


def report():
    d = pd.read_csv(OUT / "results.csv")
    pd.set_option("display.width", 220, "display.float_format", "{:.3f}".format)
    print("\n== acceptance rate (share of 8 s segments accepted), mean over recordings")
    a = d[d.test.isin(["negative", "positive", "wearable"])].groupby(["test", "as", "src"]).accept.agg(["mean", "max", "size"])
    print(a.to_string())
    s = d[d.test == "snr"].groupby(["kind", "snr"]).accept.mean().unstack("kind")
    print("\n== SNR sweep: clean VitalDB PPG + noise, share of segments accepted")
    print(s.sort_index(ascending=False).to_string())
    i = d[d.test == "injection"].groupby("src")[["abs", "err", "noise_beats_kept", "clean_beats_kept"]].agg(["mean", "median"])
    print("\n== 30 % noise injected (20 clean VitalDB windows): theory filter RMSSD error (ms)")
    print(i.to_string())
    h = d[d.test == "wearable_hrv"].groupby(["setting", "gate", "src"]).agg(abs=("abs", "median"), signed=("err", "median"),
                                                                           kept=("beats_kept", "median")).unstack("src")
    print("\n== wearable end to end, theory filter (posterior HRV): RMSSD error (ms), median over records")
    print(h.to_string())
    W = pd.read_csv(OUT / "wearable_segments.csv")
    print("\n== wearable segments: accepted share and PPG-ECG beat consistency (accepted vs rejected)")
    print(W.groupby(["activity", "accepted"]).agg(n=("record", "size"), consistent=("ppg_ecg_consistent", "mean")).unstack("accepted").to_string())


if __name__ == "__main__":
    main()
