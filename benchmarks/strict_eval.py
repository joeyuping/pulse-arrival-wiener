#!/usr/bin/env python3
"""Strict cohort as a clean test set for models trained on the less strict cohort (vitaldb_cv.py).

The strict cohort (one-to-one ECG-PPG beat matching, no missed beats; one window per patient) is not used for
training. Each strict window is scored by a model that never saw its patient: the held-out fold model of
vitaldb_cv.py if the patient also has a less strict window, otherwise the model trained on the whole less strict
cohort. Scored with the exact paired evaluation (score_predictions).

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper python benchmarks/strict_eval.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from devmodels import NOISY, POST, RESULTS, dev_table
from mixed_training import make
from adaptive_learned import LearnedAdaptiveModel
from ppg2ecg.dataset import load_cohort
from ppg2ecg.evaluation import score_predictions
from ppg2ecg.model import load_model
from structured_v2 import StructuredV2
from train_cnn_on_noisy import noisy_runs_table
from vitaldb_cv import PLAN

CV = RESULTS / "vitaldb_cv"
OUT = RESULTS / "strict_eval"
STAGE = {"none": "learned_corrected", "clean": "learned_corrected_then_clean",
         "median3": "learned_corrected_then_adaptive_median3"}[POST]


def get(path, kind, seed, train_fn):
    if path.exists():
        if kind == "structured":
            return StructuredV2.load(path)
        return LearnedAdaptiveModel.load(path) if kind == "adaptive_learned" else load_model(path)
    m = make(kind, seed).fit(train_fn())
    m.save(path)
    return m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    segs = load_cohort(NOISY)
    folds = np.zeros(len(segs), int)
    for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
        folds[te] = k
    fold_of = {s.subject: f for s, f in zip(segs, folds)}
    strict = dev_table()
    strict["model_fold"] = strict.subject.map(fold_of).fillna(-1).astype(int)
    print(f"strict windows {strict.case.nunique()}; patients also in the less strict cohort: "
          f"{strict[strict.model_fold >= 0].case.nunique()}", flush=True)
    rows = []
    for kind, seeds in PLAN:
        for seed in seeds:
            for k in [-1, 0, 1, 2, 3, 4]:
                te = strict[strict.model_fold == k]
                if te.empty:
                    continue
                name = "all" if k < 0 else f"f{k}"
                train = (lambda: noisy_runs_table(segs)) if k < 0 else \
                    (lambda k=k: noisy_runs_table([s for s, f in zip(segs, folds) if f != k]))
                m = get(CV / "models" / f"{name}_{kind}_s{seed}.pt", kind, seed, train)
                for r in score_predictions(te, m.predict_table(te), kind):
                    if r["stage"] in (STAGE, "raw_ppg", "clean_only", "adaptive_median3_only"):
                        rows.append({**r, "kind": kind, "seed": seed, "model_fold": k})
            print(f"  {kind} s{seed}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "by_case.csv", index=False)
    pd.set_option("display.width", 220, "display.float_format", "{:.3f}".format)
    cols = ["abs_err_rmssd_ms", "err_rmssd_ms", "abs_err_sdnn_ms", "beat_time_rmse_ms"]
    print(d[d.stage != STAGE].drop_duplicates(["case", "stage"]).groupby("stage")[cols].mean().to_string())
    m = d[d.stage == STAGE]
    print(m.groupby(["kind", "seed"])[cols].mean().groupby("kind").agg(["mean", "std"]).to_string())


if __name__ == "__main__":
    main()
