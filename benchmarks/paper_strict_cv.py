#!/usr/bin/env python3
"""PAW within the strict cohort (Table S4 / learner comparison): five-fold patient-level cross-validation on the strict
windows, the same folds as benchmark_models.py / extra_models.py (ppg2ecg.evaluation.case_folds), seed 42.
Scored like paper_strict.py: HRV of the MMSE beat times ("learned_corrected_then_clean") and of the HRV beat train
("learned_posterior").

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper python benchmarks/paper_strict_cv.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from devmodels import RESULTS, dev_table
from mixed_training import make
from ppg2ecg.evaluation import POSTERIOR_STAGE, case_folds, score_predictions
from ppg2ecg.pipeline import posterior_hrv

OUT = RESULTS / "paper"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    strict = dev_table()
    folds = case_folds(strict, 5)
    rows = []
    for k in range(5):
        tr, te = strict[folds != k], strict[folds == k]
        m = make("structured", 42).fit(tr)
        post = {}
        for case, g in te.groupby("case", sort=False):
            t = g.ppg_time_s.to_numpy(float)
            post[case] = posterior_hrv(m, t, np.zeros(len(t), int))
        for r in score_predictions(te, m.predict_table(te), "theory", posterior=post):
            if r["stage"] in (POSTERIOR_STAGE, "learned_corrected_then_clean"):
                rows.append({**r, "fold": k})
        print(f"  fold {k}: {te.case.nunique()} windows", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "strict_cv_theory_by_case.csv", index=False)
    cols = ["abs_err_mean_hr_bpm", "abs_err_sdnn_ms", "abs_err_rmssd_ms", "abs_err_hf_power_ms2", "abs_err_lf_hf_ratio",
            "ibi_mae_ms", "beat_time_rmse_ms"]
    pd.set_option("display.width", 220, "display.float_format", "{:.3f}".format)
    print(d.groupby("stage")[cols].mean().to_string())


if __name__ == "__main__":
    main()
