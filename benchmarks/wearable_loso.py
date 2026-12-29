#!/usr/bin/env python3
"""Does in-domain training remove the resting underestimation? Leave-one-subject-out on the wearable dataset.

22 healthy adults x sit / walk / run (pleth_2; s13_walk excluded). For each held-out adult, models are trained on
the other 21 adults' recordings (all activities; labels from PPG peaks paired with the annotated R peaks, split at
gaps and ECG-flagged intervals) and tested end to end on the held-out adult's recordings.

    wearable           trained on the other adults only
    vitaldb+wearable   less strict VitalDB cohort + the other adults (seed 42; adaptive linear models only)
    vitaldb            for reference: whole-cohort VitalDB models (vitaldb_cv.py), same recordings

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper python benchmarks/wearable_loso.py
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import wfdb

from devmodels import NOISY, POST, RESULTS
from mixed_training import make
from ppg2ecg.dataset import Segment, load_cohort
from ppg2ecg.detection import detect_ppg_peaks, match_ppg_to_ecg
from ptt_external import e2e_rows
from ptt_to_vitaldb import CH, PTT
from train_cnn_on_noisy import noisy_runs_table

OUT = RESULTS / "wearable_loso"
WEARABLE = [(k, tuple(int(s) for s in v.split("/"))) for k, v in (x.split(":") for x in os.environ.get(
    "LOSO_WEARABLE", "calibrated:42/1/2,adaptive_learned:42/1/2,cnn:42/1/2,structured:42").split(","))]
COMBINED = tuple(os.environ.get("LOSO_COMBINED", "calibrated,adaptive_learned").split(","))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recs = {}
    for rec in [ln.strip() for ln in open(PTT / "RECORDS") if ln.strip() and ln.strip() != "s13_walk"]:
        r = wfdb.rdrecord(str(PTT / rec))
        fs = float(r.fs)
        R = np.asarray(wfdb.rdann(str(PTT / rec), "atr").sample, int)
        peaks = detect_ppg_peaks(r.p_signal[:, r.sig_name.index(CH)], fs, polarity="inverted")
        pairs = match_ppg_to_ecg(R, peaks, fs)
        recs[rec] = {"fs": fs, "R": R, "peaks": peaks,
                     "seg": Segment(name=rec, fs=fs, ecg_r_idx=pairs[:, 0], ppg_peak_idx=pairs[:, 1])}
    vitaldb = noisy_runs_table(load_cohort(NOISY)) if COMBINED and COMBINED != ("",) else None
    subjects = sorted({k.split("_")[0] for k in recs}, key=lambda s: int(s[1:]))
    rows, t0 = [], time.time()
    for s in subjects:
        train = noisy_runs_table([v["seg"] for k, v in recs.items() if k.split("_")[0] != s])
        models = {f"wearable|{kind}|{seed}": make(kind, seed).fit(train) for kind, seeds in WEARABLE for seed in seeds}
        if vitaldb is not None:
            both = pd.concat([vitaldb[train.columns], train], ignore_index=True)
            models.update({f"vitaldb+wearable|{kind}|42": make(kind, 42).fit(both) for kind in COMBINED if kind})
        for k, v in recs.items():
            if k.split("_")[0] == s:
                for r in e2e_rows(k, CH, v["peaks"], v["R"], v["fs"], models, post=POST):
                    setting, kind, seed = r["stage"].split("|") if "|" in r["stage"] else ("-", r["stage"], "-")
                    rows.append({**r, "setting": setting, "kind": kind, "seed": seed, "activity": k.split("_")[1]})
        pd.DataFrame(rows).to_csv(OUT / "by_record.csv", index=False)
        print(f"  {s}: {train.case.nunique()} training runs ({time.time() - t0:.0f} s)", flush=True)
    report()


def report():
    d = pd.read_csv(OUT / "by_record.csv")
    ref = RESULTS / "vitaldb_cv" / "wearable_by_record.csv"
    if ref.exists():
        v = pd.read_csv(ref)
        v = v[v.seed != "-"].assign(setting="vitaldb")
        d = pd.concat([d, v[d.columns.intersection(v.columns)]], ignore_index=True)
    per = d.groupby(["setting", "kind", "activity", "record"])[["abs_err_rmssd_ms", "err_rmssd_ms", "abs_err_sdnn_ms"]].mean()
    pd.set_option("display.width", 220, "display.float_format", "{:.2f}".format)
    print("\n== RMSSD error (ms), median over held-out recordings (seeds averaged per recording)")
    print(per.groupby(["setting", "kind", "activity"]).agg(abs=("abs_err_rmssd_ms", "median"),
                                                           signed=("err_rmssd_ms", "median"))
          .unstack("activity").to_string())


if __name__ == "__main__":
    main()
