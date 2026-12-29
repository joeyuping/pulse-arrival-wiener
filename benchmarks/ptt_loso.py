#!/usr/bin/env python3
"""Is the failure at rest on the wearable dataset a limit of the method or of the training domain?

Leave-one-subject-out on the PTT dataset (22 subjects): train on the other 21 subjects' recordings (all
activities, primary channel pleth_2), test end to end on the held-out subject. Training labels come from
PPG peaks paired with the annotated R peaks, split at PPG gaps and at ECG-flagged intervals (as in
train_cnn_on_noisy.py). Variants: CNN and calibrated linear, trained on PTT only or on strict VitalDB + PTT.

    python benchmarks/ptt_loso.py
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from devmodels import RESULTS, dev_table
from ppg2ecg.calibrated import CalibratedLinearModel
from ppg2ecg.cnn import CNNDeviationModel
from ppg2ecg.dataset import Segment
from ppg2ecg.detection import detect_ppg_peaks, match_ppg_to_ecg
from ptt_external import CHANNELS, EXCLUDE, e2e_rows  # noqa: F401
from train_cnn_on_noisy import noisy_runs_table

DATA = Path(os.environ.get("PPG2ECG_PTT", "data/pulse_transit_time_ppg"))
OUT = RESULTS / "ptt_loso"
CH = "pleth_2"


def main():
    import wfdb

    OUT.mkdir(parents=True, exist_ok=True)
    strict = dev_table()
    recs = {}
    for rec in [r for r in (DATA / "RECORDS").read_text().split() if r not in EXCLUDE]:
        r = wfdb.rdrecord(str(DATA / rec))
        fs = float(r.fs)
        R = np.asarray(wfdb.rdann(str(DATA / rec), "atr").sample, int)
        peaks = detect_ppg_peaks(r.p_signal[:, r.sig_name.index(CH)], fs, polarity="inverted")
        pairs = match_ppg_to_ecg(R, peaks, fs)
        recs[rec] = {"fs": fs, "R": R, "peaks": peaks,
                     "seg": Segment(name=rec, fs=fs, ecg_r_idx=pairs[:, 0], ppg_peak_idx=pairs[:, 1])}
    subjects = sorted({k.split("_")[0] for k in recs})
    rows = []
    for s in subjects:
        train_ptt = noisy_runs_table([v["seg"] for k, v in recs.items() if k.split("_")[0] != s])
        both = pd.concat([strict[train_ptt.columns], train_ptt], ignore_index=True)
        models = {"cnn_ptt": CNNDeviationModel(seed=42, threads=12).fit(train_ptt),
                  "cnn_strict_plus_ptt": CNNDeviationModel(seed=42, threads=12).fit(both),
                  "calibrated_ptt": CalibratedLinearModel(seed=42, threads=12).fit(train_ptt),
                  "calibrated_strict_plus_ptt": CalibratedLinearModel(seed=42, threads=12).fit(both)}
        for k, v in recs.items():
            if k.split("_")[0] == s:
                rows += [r for r in e2e_rows(k, CH, v["peaks"], v["R"], v["fs"], models)
                         if r["stage"] not in ("raw_ppg", "clean_only", "median3_only")]
        print(f"  {s}: trained on {train_ptt.case.nunique()} runs", flush=True)
    d = pd.DataFrame(rows)
    d["activity"] = d.record.str.split("_").str[1]
    d.to_csv(OUT / "by_record.csv", index=False)
    s = d.groupby(["stage", "activity"])[["abs_err_rmssd_ms", "err_rmssd_ms", "abs_err_sdnn_ms", "abs_err_mean_hr_bpm"]].median()
    pd.set_option("display.width", 200)
    print(s.round(2).unstack("activity").to_string())


if __name__ == "__main__":
    main()
