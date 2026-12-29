#!/usr/bin/env python3
"""Test strict-set-trained models on the less strict VitalDB 'reasonable80' cohort (902 segments).

Each segment is one random 300 s interior window per case, kept when >= 80% of beats matched. Unlike the
strict cohort, the matched beat stream has gaps (missed/unmatched beats). Gap handling, PPG-only as on a device:
  - split the beat stream into contiguous runs wherever the PPG IBI is > 1.6x or < 0.5x the segment median;
  - run each model per run (runs < 30 beats are skipped); IBI post-processing per run (PPG2ECG_POST:
    artifact cleaning by default; baselines: no processing, cleaning only, cleaning + adaptive median-3);
  - HRV from within-run intervals only. Intervals whose ECG IBI is flagged by the IBI artifact cleaner are
    excluded from BOTH signals (ECG reference artifacts, not PPG errors).

Models are trained on the strict development cohort only (see devmodels.py; random forest, and the CNN and
calibrated model with three seeds each). Segments whose PATIENT (VitalDB subject id) is also in the
strict set are reported separately (same patient, different surgery or window).

    python benchmarks/external_reasonable80.py --data $PPG2ECG_LESS_STRICT
"""
from __future__ import annotations

import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from devmodels import NOISY, POST, RESULTS, STRICT, dev_models, model_family
from ppg2ecg.hrv import hrv_metrics
from ppg2ecg.dataset import load_cohort
from ppg2ecg.ibi import clean_and_smooth_ibi, clean_ibi, clean_ibi_nan, postprocess_ibi
from ppg2ecg.pipeline import MIN_RUN, predict_deviation_windowed, split_runs

OUT = RESULTS / "external_reasonable80"
METRICS = ["mean_hr_bpm", "sdnn_ms", "rmssd_ms", "pnn50_pct"]


def runs_from_ppg(ppg_t: np.ndarray) -> list[np.ndarray]:
    """Contiguous runs (>= MIN_RUN beats) between PPG detection gaps; same rule as the inference pipeline."""
    run_id = split_runs(ppg_t, MIN_RUN)
    return [np.flatnonzero(run_id == r) for r in np.unique(run_id[run_id >= 0])]


def time_metrics(ibis: list[np.ndarray]) -> dict:
    """mean HR / SDNN over all valid intervals; successive differences only within each contiguous piece."""
    allv = np.concatenate([v[np.isfinite(v)] for v in ibis]) if ibis else np.array([])
    d = np.concatenate([np.diff(v)[np.isfinite(np.diff(v))] for v in ibis]) if ibis else np.array([])
    if len(allv) < 30 or len(d) < 20:
        return {m: np.nan for m in METRICS}
    # pieces joined with a NaN gap between them; indices by NeuroKit2 (ppg2ecg.hrv); stamps are the cumulative
    # intervals within each piece, so no successive difference spans two pieces
    x = np.concatenate([np.r_[np.asarray(v, float), np.nan] for v in ibis])
    t = np.nancumsum(np.where(np.isfinite(x), x, 1e6)) / 1000.0
    h = hrv_metrics(t, x, frequency=False)
    return {m: h[m] for m in METRICS}


def evaluate(seg, models: dict, post: str = POST) -> list[dict]:
    ecg_t, ppg_t = seg.ecg_times_s, seg.ppg_times_s
    runs = runs_from_ppg(ppg_t)
    if not runs:
        return []
    rows = []
    stage_ibis = {k: [] for k in ["ecg", "raw_ppg", "clean_only", "median3_only"] + [f"{m}" for m in models]}
    beat_resid = {m: [] for m in models}
    beat_resid["raw_ppg"] = []
    for r in runs:
        e, p = ecg_t[r], ppg_t[r]
        e_ibi = np.diff(e) * 1000.0
        bad = ~clean_ibi_nan(e_ibi)[1]                     # ECG-reference artifacts: drop from both signals
        def masked(v):
            v = np.asarray(v, float).copy()
            v[bad] = np.nan
            return v
        stage_ibis["ecg"].append(masked(e_ibi))
        stage_ibis["raw_ppg"].append(masked(np.diff(p) * 1000.0))
        stage_ibis["clean_only"].append(masked(clean_ibi(np.diff(p) * 1000.0)))
        stage_ibis["median3_only"].append(masked(clean_and_smooth_ibi(np.diff(p) * 1000.0)))
        beat_resid["raw_ppg"].append((p - e) * 1000.0)
        for name, m in models.items():
            corr = p - predict_deviation_windowed(m, p) / 1000.0   # ~300 s windows, as in training
            stage_ibis[name].append(masked(postprocess_ibi(np.diff(corr) * 1000.0, post)))
            beat_resid[name].append((corr - e) * 1000.0)
    ref = time_metrics(stage_ibis["ecg"])
    n_beats = int(sum(len(r) for r in runs))
    for stage, ibis in stage_ibis.items():
        if stage == "ecg":
            continue
        got = time_metrics(ibis)
        row = {"segment": seg.name, "stage": stage, "n_runs": len(runs), "n_beats_used": n_beats,
               "coverage": n_beats / len(ppg_t)}
        for mtr in METRICS:
            row[f"abs_err_{mtr}"] = abs(got[mtr] - ref[mtr]) if np.isfinite(got[mtr]) and np.isfinite(ref[mtr]) else np.nan
        key = stage if stage in beat_resid else None
        if key:
            res = np.concatenate(beat_resid[key])
            res = res - np.median(res)
            row["beat_time_rmse_ms"] = float(np.sqrt(np.mean(res**2)))
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=NOISY)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    strict_subjects = {s.subject for s in load_cohort(STRICT, one_per_subject=False)}
    models = dev_models()
    rows = []
    segs = load_cohort(a.data)
    for i, seg in enumerate(segs, 1):
        for r in evaluate(seg, models):
            r["patient_in_strict_set"] = seg.subject in strict_subjects   # by VitalDB subject id, not case
            rows.append(r)
        if i % 100 == 0:
            print(f"  {i}/{len(segs)}", flush=True)
    d = pd.DataFrame(rows)
    d["model"] = d.stage.map(model_family)
    d["post"] = POST
    d.to_csv(OUT / "by_segment.csv", index=False)
    cols = [f"abs_err_{m}" for m in METRICS] + ["beat_time_rmse_ms"]
    order = ["raw_ppg", "clean_only", "median3_only", "random_forest", "cnn", "calibrated"]
    summ = []
    for grp, g in [("all", d), ("new patients", d[~d.patient_in_strict_set]), ("strict-set patients", d[d.patient_in_strict_set])]:
        s = g.groupby("model")[cols].mean().reindex(order)
        s.insert(0, "n_segments", g.groupby("model").segment.nunique().reindex(order))
        s.insert(0, "group", grp)
        summ.append(s)
    summ = pd.concat(summ)
    summ.to_csv(OUT / "summary.csv")
    seg_info = d.drop_duplicates("segment")
    print(f"segments evaluated {seg_info.segment.nunique()} / {len(segs)}; median runs per segment "
          f"{seg_info.n_runs.median():.0f}; median coverage {seg_info.coverage.median():.0%}")
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
