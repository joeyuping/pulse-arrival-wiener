#!/usr/bin/env python3
"""Rho et al. (2026), CNN denoising-autoencoder ensemble + PRV tracking, with the authors' code and pretrained
weights, on the wearable recordings and the strict VitalDB cohort. Inference only: the weights were trained on wrist
PPG (IEEE SPC 2015, PPG-DaLiA); their training code is not public, so the models are applied as released.

The authors' code is GPL-3.0 and is not part of this repository. Clone it and point RHO_DIR at the checkout:

    git clone https://github.com/rhogianluca94/A-CNN-DAE-approach-for-estimating-HRV-from-wrist-PPG-devices-in-daily-activities rho
    RHO_DIR=rho PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper \
        python benchmarks/rho_cnn_dae.py [wearable|strict]

Two outputs are scored, each against the ECG of the same recording:

    beats    pulse peaks of the denoised PPG (their MSPTD detector), passed through the same interval cleaning as
             every other method; HRV of the whole recording (scored like Table 4 / Table S3)
    tracked  their final output, RMSSD (and stdRR) per 10 s segment after PRV tracking, averaged over the recording,
             against the ECG RMSSD of the same 10 s segments, averaged likewise (scored at their native resolution)

Their preprocessing inverts the signal; the polarity of the input is chosen per dataset (``--flip``) as the one that
gives the better result, which favours the baseline.
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ppg2ecg.dataset import build_table, load_cohort, load_segment
from ppg2ecg.hrv import hrv_metrics, series_rmssd_sdnn
from ppg2ecg.ibi import clean_ibi_nan
from ppg2ecg.pipeline import correct_beat_times

RHO = Path(os.environ.get("RHO_DIR", "rho")).resolve()
sys.path.insert(0, str(RHO))
STRICT = Path(os.environ.get("PPG2ECG_STRICT", "data/strict_clean427"))
OUT = Path(os.environ.get("PPG2ECG_RESULTS", "results/benchmark")) / "rho_cnn_dae"
METRICS = ["mean_hr_bpm", "sdnn_ms", "rmssd_ms"]


class Zero:
    def predict_deviation(self, t):
        return np.zeros(len(t))


def rho_beats(ppg, fs, flip):
    """Their pipeline up to the peak times (s) of the denoised PPG, and their tracked 10 s RMSSD / stdRR."""
    import torch
    from PPGdenoising import PPGdenoising

    with contextlib.redirect_stdout(io.StringIO()):
        d = PPGdenoising(srateOrig=fs)
        x = d.prepData(data_ppg=np.asarray(-ppg if flip else ppg, float), winLen=8, overlap=0)
        den, _ = d.runDenoisingModel(ppg_data=x)
        _, _, p = PPGdenoising.detect_peaks_msptd_V2(torch.tensor(den).squeeze(1), srate=d.srate)
        hr, stdrr, rmssd = d.getPRVfeatures(ppg_data=den, step=None)
    return p.numpy().astype(float), np.asarray(rmssd, float), np.asarray(stdrr, float)


def segments_10s(rr_s):
    """Their segmentation of an RR series (s) into consecutive 10 s segments (PRVtracking.segment_rr_intervals)."""
    from trackingAlgorithm import PRVtracking
    return PRVtracking(4, 8, 16, 20, 5, 16, 3).segment_rr_intervals(np.asarray(rr_s, float))


def score(name, ecg_t, ppg, fs, flip, extra=None):
    """ecg_t: reference R-peak times (s), on the same clock as the PPG samples."""
    beats, rmssd10, std10 = rho_beats(ppg, fs, flip)
    ref_ibi = clean_ibi_nan(np.diff(ecg_t) * 1000)[0]
    ref = hrv_metrics(ecg_t[1:], ref_ibi, frequency=False)
    got = correct_beat_times(Zero(), beats, post="clean").hrv()
    row = {"record": name, "flip": flip, "n_beats": len(beats), "n_ref": len(ecg_t), **(extra or {})}
    # diagnostic: drop intervals that span a boundary of their independently normalised 8 s windows
    ibi = np.diff(beats) * 1000
    ibi[np.floor(beats[1:] / 8.0) != np.floor(beats[:-1] / 8.0)] = np.nan
    nb = hrv_metrics(beats[1:], clean_ibi_nan(ibi)[0], frequency=False)
    row["rho_nb_rmssd_ms"] = nb["rmssd_ms"]
    row["err_nb_rmssd_ms"] = nb["rmssd_ms"] - ref["rmssd_ms"]
    for k in METRICS:
        row[f"ecg_{k}"], row[f"rho_{k}"] = ref[k], got[k]
        row[f"err_{k}"] = got[k] - ref[k]
        row[f"abs_err_{k}"] = abs(got[k] - ref[k])
    # native output: 10 s RMSSD after tracking vs ECG RMSSD of the same segmentation
    seg = segments_10s(np.diff(ecg_t))
    ecg10 = np.array([series_rmssd_sdnn(np.asarray(s) * 1000)[0] for s in seg])
    n = min(len(ecg10), len(rmssd10))
    row.update({"tracked_rmssd10_ms": float(np.nanmean(rmssd10[:n])), "ecg_rmssd10_ms": float(np.mean(ecg10[:n])),
                "n10": n})
    row["abs_err_tracked_rmssd10_ms"] = abs(row["tracked_rmssd10_ms"] - row["ecg_rmssd10_ms"])
    row["err_tracked_rmssd10_ms"] = row["tracked_rmssd10_ms"] - row["ecg_rmssd10_ms"]
    return row


def wearable(flip):
    import wfdb
    from ptt_to_vitaldb import CH, PTT
    rows = []
    for rec in [ln.strip() for ln in open(PTT / "RECORDS") if ln.strip() and ln.strip() != "s13_walk"]:
        r = wfdb.rdrecord(str(PTT / rec))
        R = np.asarray(wfdb.rdann(str(PTT / rec), "atr").sample, int) / r.fs
        rows.append(score(rec, R, r.p_signal[:, r.sig_name.index(CH)], float(r.fs), flip,
                          {"activity": rec.split("_")[1]}))
        print(f"  {rec}: RMSSD ECG {rows[-1]['ecg_rmssd_ms']:.1f}  Rho beats {rows[-1]['rho_rmssd_ms']:.1f}", flush=True)
    return pd.DataFrame(rows)


def strict(flip):
    table = build_table(load_cohort(STRICT))
    ref = {c: g.ecg_time_s.to_numpy(float) for c, g in table.groupby("case")}
    rows = []
    for i, name in enumerate(ref):
        s = load_segment(STRICT / f"{name}.npz", load_waveforms=True)
        rows.append(score(name, ref[name], np.nan_to_num(s.ppg), s.fs, flip))
        if i % 50 == 0:
            print(f"  {i}/{len(ref)}", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "wearable"
    flips = [int(f) for f in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["0", "1"])]
    OUT.mkdir(parents=True, exist_ok=True)
    for flip in flips:
        p = OUT / f"{what}_flip{flip}.csv"
        d = pd.read_csv(p) if p.exists() else (wearable if what == "wearable" else strict)(flip)
        d.to_csv(p, index=False)
        by = d.groupby("activity") if "activity" in d else d.assign(all="all").groupby("all")
        cols = ["abs_err_mean_hr_bpm", "abs_err_sdnn_ms", "abs_err_rmssd_ms", "err_rmssd_ms",
                "abs_err_tracked_rmssd10_ms", "err_tracked_rmssd10_ms"]
        pd.set_option("display.width", 200, "display.float_format", "{:.2f}".format)
        print(f"{what}, flip={flip}: median (mean for strict below)")
        print(by[cols].median().to_string())
        if what == "strict":
            print(by[cols].mean().to_string())
