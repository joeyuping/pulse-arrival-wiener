#!/usr/bin/env python3
"""Pretrained theory filters for the library (pretrained/theory_*.pt, .npz (NumPy inference) + .json).

    theory_vitaldb    whole less strict VitalDB cohort (one 5-min window per patient, >= 80 % matched beats; the
                      vitaldb_cv.py whole-cohort model, re-saved in the library format)
    theory_wearable   all 22 adults of the wearable PTT dataset (sit / walk / run, pleth_2)

    PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper PYTHONPATH="src;benchmarks" python benchmarks/export_theory_pretrained.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from devmodels import RESULTS
from ppg2ecg.theory import TheoryFilter
from structured_posterior import wearable_records
from train_cnn_on_noisy import noisy_runs_table

PRE = Path(__file__).resolve().parents[1] / "pretrained"
COMMON = {
    "model": "theory filter (pulse-arrival Wiener filter, ppg2ecg.theory.TheoryFilter)",
    "architecture": "PPG IBI = ECG IBI + jitter difference; AR(2) true-IBI spectrum + white beat-time jitter; Wiener "
                    "(MMSE) IBI correction + slow IBI-level delay term; parameters (a1, a2, log q, log sigma^2, beta) "
                    "= base + Linear(6,5) of six standardised PPG interval statistics; 40 trainable parameters "
                    "(52 numbers with the standardisation)",
    "hrv": "every HRV index from the square-root Wiener (G^1/2) beat train (CorrectionResult.hrv_ibi_ms, "
           "correct_beat_times(...).hrv(); causal form ppg2ecg.theory_causal.causal_hrv); the MMSE beat times "
           "(corrected_times_s) are the timing output",
    "training": "Adam lr 1e-2, cosine, 60 epochs, 16 windows/batch, Huber(deviation/20) + 2 |RMSSD(G^1/2 train) - "
                "ECG RMSSD|/20, seed 42",
    "trained_with": {"torch": torch.__version__, "numpy": np.__version__},
}


def save(m, name, info):
    m.save(PRE / f"{name}.pt")
    m.export_numpy(PRE / f"{name}.npz")                 # same model, NumPy-only inference (CLI default: wearable)
    (PRE / f"{name}.json").write_text(json.dumps({**COMMON, **info}, indent=2), encoding="utf-8")
    print("wrote", PRE / f"{name}.pt")


def main():
    v = TheoryFilter.load(RESULTS / "vitaldb_cv" / "models" / "all_structured_s42.pt")
    save(v, "theory_vitaldb", {
        "training_data": "less strict VitalDB cohort (vitaldb_random_interior_all_reasonable80_v1, one window per "
                         "patient), gap- and ECG-artifact-free runs of matched beats",
        "validation": {"vitaldb_patient_5fold_rmssd_mae_ms": {"all_windows": 5.86, "uninterrupted": 1.54},
                       "vitaldb_e2e_nn_reference_sinus_rmssd_mae_ms": 2.67,
                       "wearable_rmssd_median_abs_err_ms": {"sit": 13.9, "walk": 6.5, "run": 8.7}},
        "note": "for clinical (fingertip / ear) PPG; on the wearable dataset it underestimates RMSSD (median error "
                "-14 ms sitting), use theory_wearable there"})
    recs = wearable_records()
    table = noisy_runs_table([r["seg"] for r in recs.values()])
    w = TheoryFilter(seed=42).fit(table)
    save(w, "theory_wearable", {
        "training_data": f"wearable PTT dataset, all 22 adults, sit/walk/run (pleth_2), {table.case.nunique()} runs, "
                         f"{len(table):,} beats",
        "validation": {"wearable_leave_one_subject_out_rmssd_median_abs_err_ms": {"sit": 1.9, "walk": 9.5, "run": 4.6},
                       "with_validity_gate": {"sit": 1.9, "walk": 3.6, "run": 3.1},
                       "note": "LOSO models (benchmarks/structured_posterior.py); this file is trained on all 22"}})


if __name__ == "__main__":
    main()
