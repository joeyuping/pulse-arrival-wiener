#!/usr/bin/env python3
"""BIDMC (PhysioNet, 53 ICU patients x 8 min, finger PPG and lead-II ECG at 125 Hz): PAW against the published
numbers of Wang et al. (JBHI 2026) and Demirel & Holz (TBME 2026), and against Demirel & Holz's own code.

    prepare   R peaks and PPG systolic peaks on the signals upsampled to 500 Hz (the reference for every method);
              also writes the input shards for Demirel & Holz's code (8 s windows at 128 Hz, 2 s hop, PPG band-passed
              0.5-8 Hz, z-scored and smoothed as in their bidcm_data_prep_to_npz.m; per-window ECG IBIs from the same
              R peaks) to $BIDMC_NPZ_DIR
    paw       PAW (i) trained on VitalDB (pretrained/theory_vitaldb, no retraining: the setting of Wang et al.'s
              external test) and (ii) trained on BIDMC with Demirel & Holz's 10-fold subject split (seed 1234)
    summary   both HRV definitions:
                beat     Task Force RMSSD / SDNN of the beat-to-beat intervals (the definition of this paper and of
                         Wang et al.)
                avg2s    RMSSD / SDNN of the series of 8 s window-mean IBIs at a 2 s step (what Demirel & Holz's
                         code computes, for estimate and ECG alike)
              windows: 0-300 s (one non-overlapping 5 min window per record, as Demirel & Holz) and 5 min windows
              starting at 0, 60, 120, 180 s (4 min overlap, as Wang et al.)

    PYTHONPATH="src;benchmarks" PPG2ECG_RESULTS=results/paper BIDMC=data/bidmc BIDMC_NPZ_DIR=data/bidmc_npz \
        python benchmarks/bidmc_eval.py prepare|paw|summary
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, filtfilt, resample_poly

from ppg2ecg.dataset import Segment
from ppg2ecg.detection import detect_ecg_r, detect_ppg_peaks, match_ppg_to_ecg
from ppg2ecg.hrv import hrv_metrics, series_rmssd_sdnn
from ppg2ecg.ibi import clean_ibi_nan
from ppg2ecg.model import load_model
from ppg2ecg.pipeline import correct_beat_times

BIDMC = Path(os.environ.get("BIDMC", "data/bidmc"))
NPZ = Path(os.environ.get("BIDMC_NPZ_DIR", "data/bidmc_npz"))
OUT = Path(os.environ.get("PPG2ECG_RESULTS", "results/benchmark")) / "bidmc"
FS = 500
ROOT = Path(__file__).resolve().parents[1]
STARTS_WANG = (0, 60, 120, 180)


def records():
    d = next(BIDMC.rglob("RECORDS")).parent
    return d, [ln.strip() for ln in open(d / "RECORDS") if ln.strip()]


def demirel_folds(n=53, k=10, seed=1234):
    """Test subjects of each fold: _split_kfold_subjects of their data_prep_bidmc.py."""
    perm = np.random.RandomState(seed).permutation(n)
    return [np.asarray(f, int) for f in np.array_split(perm, k)]


# ------------------------------------------------------------------------------------------------- prepare
def prepare():
    import wfdb
    d, recs = records()
    (OUT / "beats").mkdir(parents=True, exist_ok=True)
    NPZ.mkdir(parents=True, exist_ok=True)
    for i, rec in enumerate(recs):
        r = wfdb.rdrecord(str(d / rec))
        names = [s.strip().rstrip(",").strip() for s in r.sig_name]
        ppg, ecg, fs0 = r.p_signal[:, names.index("PLETH")], r.p_signal[:, names.index("II")], int(r.fs)
        ppg, ecg = np.nan_to_num(ppg), np.nan_to_num(ecg)
        ecg500 = resample_poly(ecg, FS, fs0)
        R = detect_ecg_r(ecg500, FS)
        A, B = second_detectors(ecg500)
        P = detect_ppg_peaks(resample_poly(ppg, FS, fs0), FS)
        # MIMIC waveforms carry a constant device lag between PPG and ECG: estimate it (the lag at which most R
        # peaks have a PPG peak 0-60 ms later), move the PPG to a 250 ms delay for pairing, then undo the shift
        lags = np.arange(-3 * FS, 3 * FS, 2)
        n_hit = [np.sum(np.searchsorted(P, R + L + 30, "right") - np.searchsorted(P, R + L, "left") > 0) for L in lags]
        shift = int(lags[int(np.argmax(n_hit))]) - int(0.25 * FS)
        pairs = match_ppg_to_ecg(R, P - shift, FS)
        pairs[:, 1] += shift
        np.savez(OUT / "beats" / f"{rec}.npz", R=R, P=P, pairs=pairs, A=A, B=B)
        # Demirel & Holz input shard
        x = resample_poly(ppg, 128, fs0)
        b, a = butter(2, [0.5 / 64, 8 / 64], "bandpass")
        x = filtfilt(b, a, x)
        x = (x - x.mean()) / x.std()
        x = uniform_filter1d(x, 32, mode="nearest")
        starts = np.arange(0, len(x) / 128 - 8 + 1e-9, 2.0)
        rt = R / FS
        win, ibis = [], np.empty(len(starts), dtype=object)
        for k, s in enumerate(starts):
            j = int(round(s * 128))
            win.append(x[j:j + 1024])
            t = rt[(rt >= s) & (rt < s + 8)]
            ibi = np.diff(t) * 1000
            ibis[k] = ibi[(ibi >= 300) & (ibi <= 2000)].astype(float)
        np.savez_compressed(NPZ / f"seg_{i + 1:02d}.npz", ppg=np.asarray(win, np.float32), ibi_ecg_ms=ibis)
        print(f"  {rec}: {len(R)} R, {len(P)} PPG peaks, {len(pairs)} pairs", flush=True)


def second_detectors(ecg):
    import neurokit2 as nk
    out = []
    for method in ("pantompkins1985", "elgendi2010"):
        try:
            c = nk.ecg_clean(ecg, sampling_rate=FS, method=method)
            out.append(np.asarray(nk.ecg_peaks(c, sampling_rate=FS, method=method)[1]["ECG_R_Peaks"], int))
        except Exception:
            out.append(np.array([], int))
    return out


def load_beats():
    _, recs = records()
    out = {}
    for rec in recs:
        z = np.load(OUT / "beats" / f"{rec}.npz")
        out[rec] = {"R": z["R"], "P": z["P"], "A": z["A"], "B": z["B"],
                    "seg": Segment(name=rec, fs=FS, ecg_r_idx=z["pairs"][:, 0], ppg_peak_idx=z["pairs"][:, 1])}
    return out


# ----------------------------------------------------------------------------------------------- scoring
def avg2s(t_s, ibi_ms, t0, t1):
    """Demirel & Holz's series: mean IBI of each 8 s window, 2 s step (IBI stamped at its end beat)."""
    m = np.isfinite(ibi_ms)
    t_s, ibi_ms = t_s[m], ibi_ms[m]
    out = []
    for s in np.arange(t0, t1 - 8 + 1e-9, 2.0):
        v = ibi_ms[(t_s >= s) & (t_s < s + 8)]
        out.append(v.mean() if len(v) else np.nan)
    return series_rmssd_sdnn(np.asarray(out))   # NeuroKit2 on the window-mean series


class Zero:
    def predict_deviation(self, t):
        return np.zeros(len(t))


def score_window(rec, v, models, t0, t1):
    R, P = v["R"] / FS, v["P"] / FS
    from causal_eval import hits
    from ppg2ecg.theory_causal import causal_hrv
    from vitaldb_cv_e2e import nn_edit
    r = R[(R >= t0) & (R < t1)]
    p = P[(P >= t0) & (P < t1)]
    # reference as in the paper's end-to-end evaluation: NN-edited ECG intervals; reliability by three detectors
    ecg_ibi = nn_edit(np.diff(r) * 1000)
    ref = hrv_metrics(r[1:], ecg_ibi, frequency=False)
    ref_a = avg2s(r[1:], ecg_ibi, t0, t1)
    a_, b_ = [x[(x / FS >= t0) & (x / FS < t1)] for x in (v["A"], v["B"])]
    ri = (r * FS).round().astype(int)
    tol = 0.05 * FS
    conf = np.mean(np.maximum(hits(ri, a_, tol), hits(ri, b_, tol))) if len(ri) else 0.0
    both = a_[hits(a_, b_, tol)] if len(a_) and len(b_) else a_
    rel = float(min(conf, np.mean(hits(both, ri, tol)) if len(both) else 1.0))
    info = {"record": rec, "t0": t0, "reliable": rel, "pct_edited": 100 * float(np.mean(~np.isfinite(ecg_ibi)))}
    raw = correct_beat_times(Zero(), p, post="none").final_ibi_ms
    h_raw = hrv_metrics(p[1:], nn_edit(raw), frequency=False)
    a_raw = avg2s(p[1:], nn_edit(raw), t0, t1)
    rows = []
    for name, m in {"uncorrected": Zero(), **models}.items():
        res = correct_beat_times(m, p, post="clean")
        h = res.hrv()
        ibi = res.hrv_ibi_ms if res.hrv_ibi_ms is not None else res.final_ibi_ms
        a = avg2s(p[1:], ibi, t0, t1)
        irr = np.nan
        if name != "uncorrected":
            c = causal_hrv(m, p)
            irr = float(np.mean(c["irregular"])) if len(c["irregular"]) else np.nan
            if irr >= 0.5:          # the causal form's fallback (causal_det_fb): report NN-edited raw PRV
                rows.append({**info, "method": name + "+fb", "irregular": irr,
                             "ecg_rmssd": ref["rmssd_ms"], "ecg_sdnn": ref["sdnn_ms"], "rmssd": h_raw["rmssd_ms"],
                             "sdnn": h_raw["sdnn_ms"], "ecg_rmssd_avg2s": ref_a[0], "ecg_sdnn_avg2s": ref_a[1],
                             "rmssd_avg2s": a_raw[0], "sdnn_avg2s": a_raw[1]})
        rows.append({**info, "method": name, "irregular": irr,
                     "ecg_rmssd": ref["rmssd_ms"], "ecg_sdnn": ref["sdnn_ms"], "rmssd": h["rmssd_ms"], "sdnn": h["sdnn_ms"],
                     "ecg_rmssd_avg2s": ref_a[0], "ecg_sdnn_avg2s": ref_a[1], "rmssd_avg2s": a[0], "sdnn_avg2s": a[1]})
        if name != "uncorrected" and not irr >= 0.5:
            rows.append({**rows[-1], "method": name + "+fb"})
    return rows


def paw():
    from mixed_training import make
    from train_cnn_on_noisy import noisy_runs_table
    beats = load_beats()
    recs = list(beats)
    pre = {"paw_vitaldb": load_model(ROOT / "pretrained" / "theory_vitaldb.npz"),
           "paw_wearable": load_model(ROOT / "pretrained" / "theory_wearable.npz")}
    # training records: reliable ECG reference and not irregular over the whole record (labels come from the ECG)
    ok = {rec: q["reliable"] >= 0.95 and q["pct_edited"] < 20
          for rec, q in ((rec, score_window(rec, beats[rec], {}, 0, beats[rec]["R"][-1] / FS + 1)[0]) for rec in recs)}
    print(f"  training-eligible records: {sum(ok.values())} of {len(recs)}", flush=True)
    rows = []
    for k, test in enumerate(demirel_folds(len(recs))):
        train = noisy_runs_table([beats[recs[i]]["seg"] for i in range(len(recs)) if i not in set(test) and ok[recs[i]]])
        models = {**pre, "paw_bidmc_cv": make("structured", 42).fit(train)}
        for i in test:
            for t0 in STARTS_WANG:
                rows += [{**r, "fold": k} for r in score_window(recs[i], beats[recs[i]], models, t0, t0 + 300)]
        print(f"  fold {k}: {len(test)} records, {train.case.nunique()} training runs", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "by_window.csv", index=False)
    summary()


def summary():
    d = pd.read_csv(OUT / "by_window.csv")
    for m in ("rmssd", "sdnn"):
        for suf in ("", "_avg2s"):
            d[f"err_{m}{suf}"] = d[f"{m}{suf}"] - d[f"ecg_{m}{suf}"]
            d[f"abs_{m}{suf}"] = d[f"err_{m}{suf}"].abs()
    d["rhythm"] = pd.cut(d.pct_edited, [-1, 5, 20, 101], labels=["sinus", "ectopy", "irregular"])
    d.to_csv(OUT / "by_window_scored.csv", index=False)
    cols = ["abs_rmssd", "abs_sdnn", "err_rmssd", "abs_rmssd_avg2s", "abs_sdnn_avg2s"]
    pd.set_option("display.width", 240, "display.float_format", "{:.2f}".format)
    first = d[d.t0 == 0]
    print("windows (first 5 min): %d; reliable ECG reference: %d; rhythm of the reliable ones:"
          % (first.record.nunique(), first[first.method == "uncorrected"].reliable.ge(.95).sum()))
    print(first[(first.method == "uncorrected") & (first.reliable >= .95)].rhythm.value_counts().to_string())
    for lab, sub in (("first 5 min, all", first), ("first 5 min, reliable reference", first[first.reliable >= .95]),
                     ("first 5 min, reliable, sinus", first[(first.reliable >= .95) & (first.rhythm == "sinus")]),
                     ("4 x 5 min (Wang), reliable", d[d.reliable >= .95])):
        g = sub.groupby("method")[cols]
        print(f"\n== {lab}: mean (median), n = {sub[sub.method == 'uncorrected'].shape[0]} windows")
        print(g.mean().round(2).astype(str).add(" (").add(g.median().round(2).astype(str)).add(")").to_string())
    print("\nECG RMSSD (beat) median %.1f ms, avg2s median %.1f ms" % (first.ecg_rmssd.median(),
                                                                       first.ecg_rmssd_avg2s.median()))


if __name__ == "__main__":
    {"prepare": prepare, "paw": paw, "summary": summary}[sys.argv[1] if len(sys.argv) > 1 else "summary"]()
