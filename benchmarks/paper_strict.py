#!/usr/bin/env python3
"""Strict cohort as a clean test set (as strict_eval.py), with the theory filter scored by its posterior estimates:
RMSSD / SDNN from the posterior formula and frequency-domain HRV from the square-root Wiener spectrum
(ppg2ecg.pipeline.posterior_hrv), next to the HRV of its MMSE beat times.

Each strict window is scored by a theory model that never saw its patient (the held-out fold model of
vitaldb_cv.py, else the model trained on the whole less strict cohort). Other methods: strict_eval/by_case.csv.

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper python benchmarks/paper_strict.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from devmodels import NOISY, RESULTS, dev_table
from ppg2ecg.dataset import load_cohort
from ppg2ecg.evaluation import POSTERIOR_STAGE, score_predictions
from ppg2ecg.pipeline import posterior_hrv
from ppg2ecg.theory import TheoryFilter

CV = RESULTS / "vitaldb_cv" / "models"
OUT = RESULTS / "paper"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    segs = load_cohort(NOISY)
    fold_of = {}
    for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
        fold_of.update({segs[i].subject: k for i in te})
    strict = dev_table()
    strict["model_fold"] = strict.subject.map(fold_of).fillna(-1).astype(int)
    rows = []
    for k in [-1, 0, 1, 2, 3, 4]:
        te = strict[strict.model_fold == k]
        if te.empty:
            continue
        m = TheoryFilter.load(CV / f"{'all' if k < 0 else f'f{k}'}_structured_s42.pt")
        post = {}
        for case, g in te.groupby("case", sort=False):
            t = g.ppg_time_s.to_numpy(float)
            post[case] = posterior_hrv(m, t, np.zeros(len(t), int))
        for r in score_predictions(te, m.predict_table(te), "theory", posterior=post):
            if r["stage"] in (POSTERIOR_STAGE, "learned_corrected_then_clean"):
                rows.append({**r, "model_fold": k})
        print(f"  fold {k}: {te.case.nunique()} windows", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "strict_theory_by_case.csv", index=False)
    pd.set_option("display.width", 220, "display.float_format", "{:.3f}".format)
    cols = ["abs_err_rmssd_ms", "err_rmssd_ms", "abs_err_sdnn_ms", "err_sdnn_ms", "abs_err_lf_power_ms2",
            "abs_err_hf_power_ms2", "abs_err_lf_hf_ratio", "err_lf_hf_ratio", "beat_time_rmse_ms"]
    print(d.groupby("stage")[[c for c in cols if c in d]].agg(["mean", "median"]).T.to_string())


if __name__ == "__main__":
    main()
