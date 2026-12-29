#!/usr/bin/env python3
"""Mixed (strict + less strict) training as the headline: adaptive linear models (handcrafted statistics or learned
encoder) and the CNN, three seeds each.

    A  less strict, new patients   5-fold subject-level split of the less strict windows (as train_cnn_on_noisy);
                                   training sets strict / mixed (strict + the less strict training folds)
    B  strict, patient-level CV    training set strict folds != k  vs  + every less strict window whose patient is
                                   not in strict fold k (no patient leakage)
    C  wearable, end to end        trained on strict / strict + all less strict; pleth_2, by activity

Training labels from less strict windows: train_cnn_on_noisy.noisy_runs_table (gap- and ECG-artifact-free runs).

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper \
        python benchmarks/mixed_training.py
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from adaptive_learned import LearnedAdaptiveModel
from structured_v2 import StructuredV2
from ppg2ecg.theory import TheoryFilter
from devmodels import NOISY, POST, RESULTS, SEEDS, dev_table
from external_reasonable80 import evaluate
from ppg2ecg.calibrated import CalibratedLinearModel
from ppg2ecg.cnn import CNNDeviationModel
from ppg2ecg.dataset import load_cohort
from ppg2ecg.evaluation import case_folds, score_predictions
from ppg2ecg.model import load_model
from ptt_external import e2e_rows
from train_cnn_on_noisy import noisy_runs_table

OUT = RESULTS / os.environ.get("MIX_OUT", "mixed_training")
KINDS = tuple(os.environ.get("MIX_KINDS", "calibrated,adaptive_learned,cnn").split(","))
PARTS = os.environ.get("MIX_PARTS", "ABC")
STAGE = {"none": "learned_corrected", "clean": "learned_corrected_then_clean",
         "median3": "learned_corrected_then_adaptive_median3"}[POST]


def make(kind, seed):
    return {"calibrated": lambda: CalibratedLinearModel(seed=seed, threads=8),
            "adaptive_learned": lambda: LearnedAdaptiveModel(seed=seed, threads=8),
            "cnn": lambda: CNNDeviationModel(seed=seed, threads=8),
            # theory (PAW) filter; THEORY_HIDDEN=16 restores the earlier 6-16-5 hypernetwork (StructuredV2 equivalent)
            "structured": lambda: TheoryFilter(seed=seed, slow=True, gamma=1.0, rmssd_weight=2.0, post_loss=True,
                                               hidden=int(os.environ.get("THEORY_HIDDEN", 0)))}[kind]()


def cached(path, kind, seed, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "structured":                          # small and fast to train; not cached
        return make(kind, seed).fit(table)
    if path.exists():
        return LearnedAdaptiveModel.load(path) if kind == "adaptive_learned" else load_model(path)
    m = make(kind, seed).fit(table)
    m.save(path)
    return m


def strict_model(kind, seed, strict):
    """Strict-only model on the whole strict cohort (shared with devmodels.dev_models for cnn / calibrated)."""
    if kind == "adaptive_learned":
        return cached(OUT / "models" / f"strict_{kind}_s{seed}.pt", kind, seed, strict)
    return cached(RESULTS / "dev_models" / f"{kind}_s{seed}.pt", kind, seed, strict)


def cat(a, b):
    return pd.concat([a[b.columns], b], ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    strict = dev_table()
    strict_subjects = set(strict.subject.unique())
    noisy = load_cohort(NOISY)
    is_new = np.array([s.subject not in strict_subjects for s in noisy])
    t0 = time.time()

    if "A" in PARTS:
        folds = np.zeros(len(noisy), int)
        for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(noisy)), groups=[s.subject for s in noisy])):
            folds[te] = k
        rows = []
        for k in range(5):
            train = cat(strict, noisy_runs_table([s for s, f in zip(noisy, folds) if f != k]))
            for kind in [k for k in KINDS if k != "cnn"]:     # CNN: cnn_noisy_training (same design)
                for seed in SEEDS:
                    models = {"strict": strict_model(kind, seed, strict),
                              "mixed": cached(OUT / "models" / f"A_f{k}_{kind}_s{seed}.pt", kind, seed, train)}
                    for seg, f, new in zip(noisy, folds, is_new):
                        if f == k and new:
                            for r in evaluate(seg, models):
                                rows.append({**r, "kind": kind, "seed": seed, "fold": k})
            print(f"  A fold {k} ({time.time() - t0:.0f} s)", flush=True)
        a = pd.DataFrame(rows)
        a.to_csv(OUT / "A_less_strict_by_segment.csv", index=False)

    if "B" in PARTS:
        sfold = case_folds(strict, 5)
        subj_fold = dict(zip(strict.subject, sfold))
        rows = []
        for k in range(5):
            tr, te = strict[sfold != k], strict[sfold == k]
            extra = noisy_runs_table([s for s in noisy if subj_fold.get(s.subject, -1) != k])
            for kind in KINDS:
                for seed in SEEDS:
                    for setting, table in (("strict", tr), ("mixed", cat(tr, extra))):
                        m = cached(OUT / "models" / f"B_{setting}_f{k}_{kind}_s{seed}.pt", kind, seed, table)
                        for r in score_predictions(te, m.predict_table(te), kind):
                            if r["stage"] in (STAGE, "raw_ppg", "clean_only"):
                                rows.append({**r, "kind": kind, "seed": seed, "setting": setting, "fold": k})
            print(f"  B fold {k} ({time.time() - t0:.0f} s)", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "B_strict_cv_by_case.csv", index=False)

    if "C" in PARTS:
        import wfdb

        from ppg2ecg.detection import detect_ppg_peaks
        from ptt_to_vitaldb import CH, PTT

        allnoisy = cat(strict, noisy_runs_table(noisy))
        models = {}
        for kind in KINDS:
            for seed in SEEDS:
                models[f"strict|{kind}|{seed}"] = strict_model(kind, seed, strict)
                models[f"mixed|{kind}|{seed}"] = cached(OUT / "models" / f"C_mixed_{kind}_s{seed}.pt", kind, seed, allnoisy)
        rows = []
        for rec in [ln.strip() for ln in open(PTT / "RECORDS") if ln.strip()]:
            if rec == "s13_walk":
                continue
            r = wfdb.rdrecord(str(PTT / rec))
            R = np.asarray(wfdb.rdann(str(PTT / rec), "atr").sample, int)
            peaks = detect_ppg_peaks(r.p_signal[:, r.sig_name.index(CH)], float(r.fs), polarity="inverted")
            for row in e2e_rows(rec, CH, peaks, R, float(r.fs), models, post=POST):
                setting, kind, seed = (row["stage"].split("|") + ["-", "-"])[:3] if "|" in row["stage"] else ("-", row["stage"], "-")
                rows.append({**row, "setting": setting, "kind": kind, "seed": seed, "activity": rec.split("_")[1]})
        pd.DataFrame(rows).to_csv(OUT / "C_wearable_by_record.csv", index=False)
        print(f"  C done ({time.time() - t0:.0f} s)", flush=True)

    report()


def report():
    pd.set_option("display.width", 220, "display.float_format", "{:.2f}".format)
    if (OUT / "A_less_strict_by_segment.csv").exists():
        a = pd.read_csv(OUT / "A_less_strict_by_segment.csv")
        base = a[a.stage.isin(["raw_ppg", "clean_only", "median3_only"])].drop_duplicates(["segment", "stage"])
        print("\n== A  less strict, new patients: mean over windows (per-seed means averaged)")
        print(base.groupby("stage")[["abs_err_rmssd_ms", "abs_err_sdnn_ms"]].mean().to_string())
        m = a[a.stage.isin(["strict", "mixed"])]
        print(m.groupby(["kind", "stage", "seed"])[["abs_err_rmssd_ms", "abs_err_sdnn_ms", "abs_err_pnn50_pct"]]
              .mean().groupby(["kind", "stage"]).agg(["mean", "std"]).to_string())
    if (OUT / "B_strict_cv_by_case.csv").exists():
        b = pd.read_csv(OUT / "B_strict_cv_by_case.csv")
        b = b[b.stage == STAGE]
        print("\n== B  strict cohort, patient-level CV")
        print(b.groupby(["kind", "setting", "seed"])[["abs_err_rmssd_ms", "abs_err_sdnn_ms"]].mean()
              .groupby(["kind", "setting"]).agg(["mean", "std"]).to_string())
    if (OUT / "C_wearable_by_record.csv").exists():
        c = pd.read_csv(OUT / "C_wearable_by_record.csv")
        print("\n== C  wearable end to end (pleth_2): median over recordings, seeds pooled")
        print(c.groupby(["kind", "setting", "activity"]).agg(abs=("abs_err_rmssd_ms", "median"),
                                                             signed=("err_rmssd_ms", "median")).unstack().to_string())


if __name__ == "__main__":
    main()
