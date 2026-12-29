#!/usr/bin/env python3
"""Reverse transfer: train on healthy wearable volunteers (PTT dataset), test on anesthetized VitalDB patients.

The VitalDB-trained models underestimate resting HRV of the PTT volunteers. This asks whether the opposite
direction works better. Models are trained on all 22 PTT subjects (primary channel pleth_2; labels from PPG
peaks paired with the annotated R peaks, as in ptt_loso.py), either on all activities or on sitting only, and
tested on
    strict     the 427 strict VitalDB windows, matched-beat scoring as in the cross-validation tables;
    external   the less strict VitalDB windows of patients absent from the strict cohort, gap-aware scoring.
Reference rows are the VitalDB-trained models (patient-level out-of-fold on strict; strict-trained on external).

    python benchmarks/ptt_to_vitaldb.py
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from external_reasonable80 import evaluate
from ppg2ecg.hrv import series_rmssd_sdnn
from ppg2ecg.calibrated import CalibratedLinearModel
from ppg2ecg.cnn import CNNDeviationModel
from ppg2ecg.dataset import Segment, build_table, load_cohort
from ppg2ecg.detection import detect_ppg_peaks, match_ppg_to_ecg
from ppg2ecg.evaluation import score_predictions
from ppg2ecg.features import ibi_context_features
from ppg2ecg.model import DeviationModel
from ptt_external import EXCLUDE
from train_cnn_on_noisy import SEEDS, noisy_runs_table

PTT = Path(os.environ.get("PPG2ECG_PTT", "data/pulse_transit_time_ppg"))
R80 = Path(os.environ.get("PPG2ECG_LESS_STRICT", "data/less_strict"))
B = Path(os.environ.get("PPG2ECG_RESULTS", "results/benchmark"))
OUT = B / "ptt_to_vitaldb"
CH = "pleth_2"
FINAL = "learned_corrected_then_adaptive_median3"


def ptt_segments() -> dict[str, Segment]:
    import wfdb

    segs = {}
    for rec in [r for r in (PTT / "RECORDS").read_text().split() if r not in EXCLUDE]:
        r = wfdb.rdrecord(str(PTT / rec))
        fs = float(r.fs)
        R = np.asarray(wfdb.rdann(str(PTT / rec), "atr").sample, int)
        peaks = detect_ppg_peaks(r.p_signal[:, r.sig_name.index(CH)], fs, polarity="inverted")
        pairs = match_ppg_to_ecg(R, peaks, fs)
        segs[rec] = Segment(name=rec, fs=fs, ecg_r_idx=pairs[:, 0], ppg_peak_idx=pairs[:, 1])
    return segs


def with_features(runs: pd.DataFrame) -> pd.DataFrame:
    """Add the IBI context features per run (noisy_runs_table returns targets only)."""
    parts = [pd.concat([g.reset_index(drop=True), ibi_context_features(g.ppg_time_s.to_numpy())], axis=1)
             for _, g in runs.groupby("case", sort=False)]
    return pd.concat(parts, ignore_index=True)


def train(table: pd.DataFrame) -> dict:
    models = {"random_forest": DeviationModel("random_forest", n_estimators=100).fit(table)}
    for s in SEEDS:
        models[f"cnn_s{s}"] = CNNDeviationModel(seed=s, threads=6).fit(table)
        models[f"calibrated_s{s}"] = CalibratedLinearModel(seed=s, threads=6).fit(table)
    return models


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    segs = ptt_segments()
    variants = {"ptt_all": [s for k, s in segs.items()],
                "ptt_sit": [s for k, s in segs.items() if k.endswith("_sit")]}
    strict = build_table(load_cohort("data/strict_clean427", one_per_subject=False))
    strict_subjects = set(strict.subject)
    r80 = [s for s in load_cohort(R80, one_per_subject=False) if s.subject not in strict_subjects]

    strict_rows, ext_rows, train_info = [], [], []
    for v, vs in variants.items():
        table = with_features(noisy_runs_table(vs))
        hrv = table.groupby("case").ecg_time_s.apply(lambda t: series_rmssd_sdnn(np.diff(t.to_numpy()) * 1000)[0])
        train_info.append({"variant": v, "records": len(vs), "runs": table.case.nunique(), "beats": len(table),
                           "train_ecg_rmssd_median": float(hrv.median())})
        print(train_info[-1], flush=True)
        models = train(table)
        for name, m in models.items():
            strict_rows += [{**r, "train": v, "model_seed": name} for r in
                            score_predictions(strict, m.predict_table(strict), name)]
        for i, seg in enumerate(r80, 1):
            ext_rows += [{**r, "train": v} for r in evaluate(seg, models)]
        print(f"  {v}: scored strict and {len(r80)} external windows", flush=True)

    s = pd.DataFrame(strict_rows)
    s["model"] = s.model_seed.str.replace(r"_s\d+$", "", regex=True)
    s.to_csv(OUT / "strict_by_case.csv", index=False)
    e = pd.DataFrame(ext_rows)
    e["model"] = e.stage.str.replace(r"_s\d+$", "", regex=True)
    e.to_csv(OUT / "external_by_segment.csv", index=False)
    pd.DataFrame(train_info).to_csv(OUT / "train_info.csv", index=False)


if __name__ == "__main__":
    main()
