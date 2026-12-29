#!/usr/bin/env python3
"""Does training the CNN on noisier recordings make it generalize better?

Training sets (CNN, 3 seeds each):
    strict    strict development cohort only (devmodels.dev_table)
    noisy     reasonable80 training folds only
    mixed     strict + reasonable80 training folds

Test: 5-fold subject-level split of the 902 reasonable80 segments; each fold's held-out segments from patients
(VitalDB subject id) NOT in the strict set (so no model has seen the patient). Scored with the gap-aware evaluation of
external_reasonable80.py. Training labels from noisy recordings: contiguous PPG runs (split_runs), further cut
wherever the ECG IBI cleaner flags an interval, so the CNN never trains on an ECG-reference artifact.

Clean check: CNN trained on noisy segments of non-strict patients only, tested on the strict cohort.
Finally the strict + all-noisy CNN (three seeds) is trained and cached for ptt_external.py.

    python benchmarks/train_cnn_on_noisy.py
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from devmodels import NOISY, POST, RESULTS, SEEDS, dev_models, dev_table
from external_reasonable80 import METRICS, evaluate
from ppg2ecg.cnn import CNNDeviationModel
from ppg2ecg.dataset import load_cohort
from ppg2ecg.evaluation import score_predictions, summarize
from ppg2ecg.ibi import clean_ibi_nan
from ppg2ecg.pipeline import MIN_RUN, split_runs

OUT = RESULTS / "cnn_noisy_training"
FINAL_STAGE = {"none": "learned_corrected", "clean": "learned_corrected_then_clean",
               "median3": "learned_corrected_then_adaptive_median3"}[POST]


def noisy_runs_table(segs) -> pd.DataFrame:
    """Training rows from noisy segments: PPG-gap runs, cut again at ECG-flagged intervals, >= MIN_RUN beats."""
    parts = []
    for seg in segs:
        tp, te = seg.ppg_times_s, seg.ecg_times_s
        run_id = split_runs(tp, MIN_RUN)
        for r in np.unique(run_id[run_id >= 0]):
            idx = np.flatnonzero(run_id == r)
            ok = clean_ibi_nan(np.diff(te[idx]) * 1000.0)[1]        # interval idx[k] -> idx[k+1] usable?
            cuts = np.flatnonzero(~ok)
            bounds = np.r_[0, cuts + 1, len(idx)]
            for k, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
                sub = idx[lo:hi]
                if len(sub) < MIN_RUN:
                    continue
                delay = (tp[sub] - te[sub]) * 1000.0
                parts.append(pd.DataFrame({"case": f"{seg.name}_r{r}_{k}", "beat_index": np.arange(len(sub)),
                                           "ecg_time_s": te[sub], "ppg_time_s": tp[sub],
                                           "deviation_ms": delay - np.median(delay)}))
    return pd.concat(parts, ignore_index=True)


def fit(table, seed):
    return CNNDeviationModel(seed=seed, threads=12).fit(table)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    strict_table = dev_table()
    strict_subjects = set(strict_table.subject.unique())
    noisy = load_cohort(NOISY)
    is_new = np.array([s.subject not in strict_subjects for s in noisy])      # patient never in the strict set
    folds = np.zeros(len(noisy), int)
    for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(noisy)), groups=[s.subject for s in noisy])):
        folds[te] = k
    print(f"noisy segments {len(noisy)} ({is_new.sum()} new patients); strict segments {strict_table.case.nunique()}")

    rows = []
    t0 = time.time()
    for seed in SEEDS:
        strict_model = fit(strict_table, seed)
        for k in range(5):
            train_noisy = noisy_runs_table([s for s, f in zip(noisy, folds) if f != k])
            models = {"strict": strict_model,
                      "noisy": fit(train_noisy, seed),
                      "mixed": fit(pd.concat([strict_table[train_noisy.columns], train_noisy], ignore_index=True), seed)}
            for seg, f, new in zip(noisy, folds, is_new):
                if f != k or not new:
                    continue
                for r in evaluate(seg, models):
                    rows.append({**r, "seed": seed, "fold": k})
            print(f"  seed {seed} fold {k}: {len(train_noisy.case.unique())} training runs, "
                  f"{len(train_noisy):,} beats  ({time.time() - t0:.0f} s)", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "by_segment.csv", index=False)
    cols = [f"abs_err_{m}" for m in METRICS] + ["beat_time_rmse_ms"]
    order = ["raw_ppg", "clean_only", "median3_only", "strict", "noisy", "mixed"]
    per_seed = d.groupby(["stage", "seed"])[cols].mean()
    mean = per_seed.groupby("stage").mean().reindex(order)
    sd = per_seed.groupby("stage").std().reindex(order)
    med = d.groupby("stage")[cols].median().reindex(order)
    mean.to_csv(OUT / "summary_mean.csv")
    pd.set_option("display.width", 220)
    print("\nNEW-patient test segments, mean over segments (averaged over 3 seeds):")
    print(mean.round(3).to_string())
    print("\nseed-to-seed SD of those means:")
    print(sd.round(3).to_string())
    print("\nmedian over segments (all seeds pooled):")
    print(med.round(3).to_string())
    p = d[d.stage.isin(["strict", "noisy", "mixed"])].pivot_table(index=["segment", "seed"], columns="stage",
                                                                   values="abs_err_rmssd_ms").dropna()
    for a, b in [("noisy", "strict"), ("mixed", "strict"), ("mixed", "noisy")]:
        print(f"RMSSD: {a} better than {b} in {np.mean(p[a] < p[b]):.0%} of segment x seed pairs")

    # clean check: train on noisy segments of non-strict patients, test on the strict cohort
    clean_rows = []
    new_noisy = noisy_runs_table([s for s, n in zip(noisy, is_new) if n])
    for seed in SEEDS:
        m = fit(new_noisy, seed)
        clean_rows += score_predictions(strict_table, m.predict_table(strict_table), f"noisy-trained s{seed}")
    cs = summarize(pd.DataFrame(clean_rows))
    cs = cs[cs.stage == FINAL_STAGE][["model", "rmssd_ms_mae", "sdnn_ms_mae", "lf_hf_ratio_mae"]]
    cs.to_csv(OUT / "clean_check.csv", index=False)
    print(f"\nclean check (trained on noisy, tested on the strict cohort, stage {FINAL_STAGE}):")
    print(cs.round(3).to_string(index=False))

    # strict + all less strict recordings, for the wearable test (ptt_external.py)
    dev_models(strict_table, tag="mixed", extra=noisy_runs_table(noisy), kinds=("cnn",))


if __name__ == "__main__":
    main()
