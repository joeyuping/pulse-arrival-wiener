#!/usr/bin/env python3
"""Single-dataset design: one VitalDB cohort, one quality filter, patient-level cross-validation.

Cohort: one 5-min window per VitalDB case at a random interior position (not in the first or last 5 min), kept if
>= 80 % of beats are matched between ECG and PPG and >= 95 % of samples are finite; one window per patient
(PPG2ECG_ONE_PER_SUBJECT=1). Training labels come from gap- and ECG-artifact-free runs of matched beats
(train_cnn_on_noisy.noisy_runs_table); every window is scored with the gap-aware evaluation
(external_reasonable80.evaluate). Results are reported overall and by signal quality (uninterrupted windows
with >= 95 % of beats usable vs the rest).

Then each model is retrained on the whole cohort and tested on the wearable dataset end to end (pleth_2).

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper python benchmarks/vitaldb_cv.py
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from devmodels import NOISY, POST, RESULTS
from external_reasonable80 import evaluate
from mixed_training import make
from adaptive_learned import LearnedAdaptiveModel
from ppg2ecg.dataset import load_cohort
from ppg2ecg.model import load_model
from train_cnn_on_noisy import noisy_runs_table

OUT = RESULTS / "vitaldb_cv"
PLAN = [(k, tuple(int(s) for s in v.split("/")))
        for k, v in (x.split(":") for x in os.environ.get(
            "CV_PLAN", "calibrated:42/1/2,adaptive_learned:42/1/2,cnn:42/1/2,structured:42").split(","))]
PARTS = os.environ.get("CV_PARTS", "cv,wearable")


def fitted(path, kind, seed, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "structured":
        return make(kind, seed).fit(table)
    if path.exists():
        return LearnedAdaptiveModel.load(path) if kind == "adaptive_learned" else load_model(path)
    m = make(kind, seed).fit(table)
    m.save(path)
    return m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    segs = load_cohort(NOISY)
    print(f"cohort: {len(segs)} windows / patients", flush=True)
    t0 = time.time()
    if "cv" in PARTS:
        folds = np.zeros(len(segs), int)
        for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
            folds[te] = k
        rows = []
        for k in range(5):
            train = noisy_runs_table([s for s, f in zip(segs, folds) if f != k])
            models = {}
            for kind, seeds in PLAN:
                for seed in seeds:
                    models[f"{kind}|{seed}"] = fitted(OUT / "models" / f"f{k}_{kind}_s{seed}.pt", kind, seed, train)
                print(f"  fold {k} {kind} trained ({time.time() - t0:.0f} s)", flush=True)
            for seg in (s for s, f in zip(segs, folds) if f == k):
                for r in evaluate(seg, models):
                    kind, seed = r["stage"].split("|") if "|" in r["stage"] else (r["stage"], "-")
                    rows.append({**r, "kind": kind, "seed": seed, "fold": k})
            pd.DataFrame(rows).to_csv(OUT / "by_window.csv", index=False)
    if "wearable" in PARTS:
        import wfdb

        from ppg2ecg.detection import detect_ppg_peaks
        from ptt_external import e2e_rows
        from ptt_to_vitaldb import CH, PTT

        allruns = noisy_runs_table(segs)
        models = {f"{kind}|{seed}": fitted(OUT / "models" / f"all_{kind}_s{seed}.pt", kind, seed, allruns)
                  for kind, seeds in PLAN for seed in seeds}
        rows = []
        for rec in [ln.strip() for ln in open(PTT / "RECORDS") if ln.strip() and ln.strip() != "s13_walk"]:
            r = wfdb.rdrecord(str(PTT / rec))
            R = np.asarray(wfdb.rdann(str(PTT / rec), "atr").sample, int)
            pk = detect_ppg_peaks(r.p_signal[:, r.sig_name.index(CH)], float(r.fs), polarity="inverted")
            for row in e2e_rows(rec, CH, pk, R, float(r.fs), models, post=POST):
                kind, seed = row["stage"].split("|") if "|" in row["stage"] else (row["stage"], "-")
                rows.append({**row, "kind": kind, "seed": seed, "activity": rec.split("_")[1]})
        pd.DataFrame(rows).to_csv(OUT / "wearable_by_record.csv", index=False)
    report()


def report():
    pd.set_option("display.width", 220, "display.float_format", "{:.2f}".format)
    if (OUT / "by_window.csv").exists():
        d = pd.read_csv(OUT / "by_window.csv")
        info = d.drop_duplicates("segment").set_index("segment")
        clean = (info.n_runs == 1) & (info.coverage >= 0.95)
        d["quality"] = np.where(d.segment.map(clean), "uninterrupted >=95% usable", "other")
        print(f"\nwindows: {d.segment.nunique()}  ({int(clean.sum())} uninterrupted, >= 95 % usable)")
        cols = ["abs_err_rmssd_ms", "abs_err_sdnn_ms", "abs_err_pnn50_pct", "abs_err_mean_hr_bpm"]
        base = d[d.seed == "-"].drop_duplicates(["segment", "stage"])
        mod = d[d.seed != "-"].groupby(["kind", "seed", "segment", "quality"])[cols].mean().reset_index()
        for q in (None, "uninterrupted >=95% usable", "other"):
            b = base if q is None else base[base.quality == q]
            m = mod if q is None else mod[mod.quality == q]
            print(f"\n== {'all windows' if q is None else q}: mean over windows (models: per-seed mean +- SD)")
            print(b.groupby("kind")[cols].mean().to_string())
            print(m.groupby(["kind", "seed"])[cols].mean().groupby("kind").agg(["mean", "std"]).to_string())
    if (OUT / "wearable_by_record.csv").exists():
        w = pd.read_csv(OUT / "wearable_by_record.csv")
        print("\n== wearable end to end (pleth_2), median over recordings, seeds pooled")
        print(w.groupby(["kind", "activity"]).agg(abs=("abs_err_rmssd_ms", "median"), signed=("err_rmssd_ms", "median"))
              .unstack().to_string())


if __name__ == "__main__":
    main()
