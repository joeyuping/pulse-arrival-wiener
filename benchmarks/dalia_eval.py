#!/usr/bin/env python3
"""PPG-DaLiA (UCI; 15 adults, about 2.5 h of daily life each; wrist PPG at 64 Hz, chest ECG at 700 Hz with the
dataset's R peaks): PAW, with the waveform validity gate, against Demirel & Holz (TBME 2026) and Rho et al.
(BSPC 2026), who report this dataset.

    convert   read S*.pkl with a NumPy-only unpickler (the pickles contain arrays only) into compact .npz files
    prepare   PPG systolic peaks on the wrist PPG upsampled to 512 Hz, the validity gate, and ECG pairing; the input
              shards for Demirel & Holz's code (8 s windows at 128 Hz, 2 s hop; PPG band-passed 0.5-8 Hz, smoothed
              and z-scored per window; wrist accelerometer resampled to 128 Hz; wrist temperature; per-window ECG IBIs)
    paw       PAW trained with Demirel & Holz's 5 subject folds (S1-3, S4-6, ...), and the wearable-trained PAW of
              this paper without retraining
    summary   RMSSD / SDNN over non-overlapping 5 and 10 min windows, both definitions (see bidmc_eval.py), with
              the coverage of the gate

    PYTHONPATH="src;benchmarks" PPG2ECG_RESULTS=results/paper DALIA=data/PPG_FieldStudy DALIA_NPZ_DIR=data/dalia_npz \
        python benchmarks/dalia_eval.py convert|prepare|paw|summary
"""
from __future__ import annotations

import importlib
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, filtfilt, resample_poly

from bidmc_eval import Zero, avg2s
from ppg2ecg.dataset import Segment
from ppg2ecg.detection import match_ppg_to_ecg
from ppg2ecg.hrv import hrv_metrics
from ppg2ecg.model import load_model
from ppg2ecg.pipeline import correct_beat_times, process_ppg

DALIA = Path(os.environ.get("DALIA", "data/PPG_FieldStudy"))
NPZ = Path(os.environ.get("DALIA_NPZ_DIR", "data/dalia_npz"))
OUT = Path(os.environ.get("PPG2ECG_RESULTS", "results/benchmark")) / "dalia"
ROOT = Path(__file__).resolve().parents[1]
FS_ECG, FS_PPG, FS = 700, 64, 512
SUBJECTS = [f"S{i}" for i in range(1, 16)]
FOLDS = [SUBJECTS[i:i + 3] for i in range(0, 15, 3)]


class _ArraysOnly(pickle.Unpickler):
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(self, mod, name):
        if (mod, name) not in self.OK:
            raise pickle.UnpicklingError(f"refusing {mod}.{name}")
        return getattr(importlib.import_module("numpy._core.multiarray" if mod == "numpy.core.multiarray" else mod),
                       name)


def convert():
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    for s in SUBJECTS:
        with open(DALIA / s / f"{s}.pkl", "rb") as f:
            d = _ArraysOnly(f, encoding="latin1").load()
        w = d["signal"]["wrist"]
        np.savez(OUT / "raw" / f"{s}.npz", rpeaks=d["rpeaks"], bvp=w["BVP"][:, 0], acc=w["ACC"], temp=w["TEMP"][:, 0],
                 activity=d["activity"][:, 0])
        print(f"  {s}: {len(d['rpeaks'])} R peaks, {len(w['BVP']) / FS_PPG / 3600:.2f} h", flush=True)


def raw(s):
    return np.load(OUT / "raw" / f"{s}.npz")


def prepare():
    (OUT / "beats").mkdir(parents=True, exist_ok=True)
    NPZ.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(SUBJECTS):
        z = raw(s)
        R = np.round(z["rpeaks"] / FS_ECG * FS).astype(int)          # R peaks on the 512 Hz clock
        bvp = z["bvp"]
        res = process_ppg(Zero(), resample_poly(bvp, FS // FS_PPG, 1), FS, post="none", gate=True)
        P = np.round(res.ppg_times_s * FS).astype(int)
        valid = res.valid
        lags = np.arange(-FS, FS, 2)
        Pv = P[valid]
        n_hit = [np.sum(np.searchsorted(Pv, R + L + 30, "right") - np.searchsorted(Pv, R + L, "left") > 0) for L in lags]
        shift = int(lags[int(np.argmax(n_hit))]) - int(0.25 * FS)
        pairs = match_ppg_to_ecg(R, Pv - shift, FS)
        pairs[:, 1] += shift
        np.savez(OUT / "beats" / f"{s}.npz", R=R, P=P, valid=valid, pairs=pairs)
        # Demirel & Holz input shard
        x = resample_poly(bvp, 2, 1)
        b, a = butter(2, [0.5 / 64, 8 / 64], "bandpass")
        x = uniform_filter1d(filtfilt(b, a, x), 32, mode="nearest")
        acc = resample_poly(z["acc"], 4, 1, axis=0)
        temp, rt = z["temp"], R / FS
        starts = np.arange(0, min(len(x), len(acc)) / 128 - 8 + 1e-9, 2.0)
        ppg_w, imu_w = np.zeros((len(starts), 1024), np.float32), np.zeros((len(starts), 1024, 3), np.float32)
        temp_w, ibis = np.empty(len(starts), dtype=object), np.empty(len(starts), dtype=object)
        for k, st in enumerate(starts):
            j = int(round(st * 128))
            seg = x[j:j + 1024]
            ppg_w[k] = (seg - seg.mean()) / (seg.std() + 1e-9)
            imu_w[k] = acc[j:j + 1024]
            temp_w[k] = temp[int(st * 4):int(st * 4) + 32].astype(float)
            t = rt[(rt >= st) & (rt < st + 8)]
            ibi = np.diff(t) * 1000
            ibis[k] = ibi[(ibi >= 300) & (ibi <= 2000)].astype(float)
        np.savez_compressed(NPZ / f"seg_{i + 1:02d}.npz", ppg=ppg_w, imu=imu_w, temp=temp_w, ibi_ecg_ms=ibis)
        print(f"  {s}: {len(R)} R, {len(P)} PPG peaks ({valid.mean():.0%} pass the gate), {len(pairs)} pairs",
              flush=True)


def load_beats():
    out = {}
    for s in SUBJECTS:
        z = np.load(OUT / "beats" / f"{s}.npz")
        out[s] = {k: z[k] for k in ("R", "P", "valid")}
        out[s]["seg"] = Segment(name=s, fs=FS, ecg_r_idx=z["pairs"][:, 0], ppg_peak_idx=z["pairs"][:, 1])
    return out


def score(s, v, models, t0, t1):
    from vitaldb_cv_e2e import nn_edit
    R, P, valid = v["R"] / FS, v["P"] / FS, v["valid"]
    r = R[(R >= t0) & (R < t1)]
    sel = (P >= t0) & (P < t1)
    p, ok = P[sel], valid[sel]
    ecg_ibi = nn_edit(np.diff(r) * 1000)
    ref = hrv_metrics(r[1:], ecg_ibi, frequency=False)
    ref_a = avg2s(r[1:], ecg_ibi, t0, t1)
    info = {"subject": s, "t0": t0, "minutes": (t1 - t0) / 60, "pct_edited": 100 * float(np.mean(~np.isfinite(ecg_ibi))),
            "ecg_rmssd": ref["rmssd_ms"], "ecg_sdnn": ref["sdnn_ms"], "ecg_rmssd_avg2s": ref_a[0], "ecg_sdnn_avg2s": ref_a[1]}
    rows = []
    for name, m, gate in [("uncorrected_nogate", Zero(), False), ("uncorrected", Zero(), True)] + \
            [(n, m, True) for n, m in models.items()]:
        res = correct_beat_times(m, p, post="clean", valid=ok if gate else None)
        h = res.hrv()
        ibi = res.hrv_ibi_ms if res.hrv_ibi_ms is not None else res.final_ibi_ms
        a = avg2s(p[1:], ibi, t0, t1)
        cover = float(np.nansum(np.where(np.isfinite(ibi), ibi, 0)) / 1000 / (t1 - t0))
        rows.append({**info, "method": name, "coverage": cover, "rmssd": h["rmssd_ms"], "sdnn": h["sdnn_ms"],
                     "rmssd_avg2s": a[0], "sdnn_avg2s": a[1]})
    return rows


def paw():
    from mixed_training import make
    from train_cnn_on_noisy import noisy_runs_table
    beats = load_beats()
    pre = {"paw_wearable": load_model(ROOT / "pretrained" / "theory_wearable.npz")}
    rows = []
    for k, test in enumerate(FOLDS):
        train = noisy_runs_table([beats[s]["seg"] for s in SUBJECTS if s not in test])
        models = {**pre, "paw_dalia_cv": make("structured", 42).fit(train)}
        for s in test:
            end = beats[s]["R"][-1] / FS
            for minutes in (5, 10):
                for t0 in np.arange(0, end - minutes * 60 + 1e-9, minutes * 60):
                    rows += [{**r, "fold": k} for r in score(s, beats[s], models, t0, t0 + minutes * 60)]
        print(f"  fold {k} {test}: {train.case.nunique()} training runs", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "by_window.csv", index=False)
    summary()


def summary():
    d = pd.read_csv(OUT / "by_window.csv")
    for m in ("rmssd", "sdnn"):
        for suf in ("", "_avg2s"):
            d[f"abs_{m}{suf}"] = (d[f"{m}{suf}"] - d[f"ecg_{m}{suf}"]).abs()
    d["err_rmssd"] = d.rmssd - d.ecg_rmssd
    cols = ["abs_rmssd", "abs_sdnn", "err_rmssd", "abs_rmssd_avg2s", "abs_sdnn_avg2s", "coverage"]
    pd.set_option("display.width", 240, "display.float_format", "{:.2f}".format)
    for minutes in (5, 10):
        sub = d[d.minutes == minutes]
        # Demirel & Holz average per subject, then over subjects
        g = sub.groupby(["method", "subject"])[cols].mean().groupby("method")
        print(f"\n== {minutes} min windows: mean over subjects of the per-subject mean (median over windows)")
        med = sub.groupby("method")[cols].median()
        print(g.mean().round(2).astype(str).add(" (").add(med.round(2).astype(str)).add(")").to_string())
    print("\nECG RMSSD median: beat %.1f ms, avg2s %.1f ms" % (d.ecg_rmssd.median(), d.ecg_rmssd_avg2s.median()))


if __name__ == "__main__":
    {"convert": convert, "prepare": prepare, "paw": paw, "summary": summary}[sys.argv[1] if len(sys.argv) > 1 else "summary"]()
