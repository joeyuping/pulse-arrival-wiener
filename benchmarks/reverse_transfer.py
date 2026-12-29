#!/usr/bin/env python3
"""Transfer in both directions, and pooled training.

VitalDB-trained PAW underestimates resting RMSSD of healthy adults (the map has only seen high jitter-to-HRV ratios).
The converse prediction: a PAW trained on the wearable recordings, applied to VitalDB (anesthetized, low HRV, high
ratio), should under-correct and overestimate RMSSD. Pooled training tests whether more representative data
removes the gap in both directions; the balanced variant replicates the wearable runs so both populations carry
equal weight.

VitalDB side (less strict cohort, patient-level 5-fold CV, scored as structured_posterior.part_cv, post_clean):
    vitaldb       fold models (existing vitaldb_cv/models/f{k}_structured_s42.pt)
    wearable      one model trained on all 65 wearable recordings (no VitalDB patient is in its training set)
    pooled        VitalDB folds != k + all wearable recordings
    pooled_bal    the same with the wearable runs replicated to match the VitalDB run count
Wearable side (leave one subject out): vitaldb, wearable, pooled (existing structured_posterior results) and
pooled_bal (new LOSO models).

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper python benchmarks/reverse_transfer.py
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.model_selection import GroupKFold

from devmodels import NOISY, RESULTS
from mixed_training import make
from ppg2ecg.dataset import load_cohort
from ppg2ecg.ibi import clean_ibi_nan
from structured_posterior import CV, OUT as SPO, pieces, pooled, posterior, subjects_of, wearable_records, wearable_rows
from structured_v2 import StructuredV2
from train_cnn_on_noisy import noisy_runs_table

OUT = RESULTS / "reverse_transfer"
JOBS = int(os.environ.get("PPG2ECG_JOBS", str(os.cpu_count())))


def balanced(vit, wear):
    r = max(1, int(round(vit.case.nunique() / wear.case.nunique())))
    reps = [wear.assign(case=wear.case + f"_dup{j}") for j in range(r)]
    t = pd.concat([vit[wear.columns]] + reps, ignore_index=True)
    # interleave the cases (the fit loop does not shuffle). The balanced models also need the NaN-safe gain of
    # ppg2ecg.theory.TheoryNet.gain: an extreme window can put the AR(2) pole on the unit circle in float32.
    order = np.random.default_rng(0).permutation(t.case.unique())
    t["case"] = pd.Categorical(t.case, categories=order, ordered=True)
    t = t.sort_values(["case"], kind="stable")
    t["case"] = t.case.astype(str)
    return t.reset_index(drop=True), r


def fit_save(path, table_fn):
    if path.exists():
        return
    torch.set_num_threads(2)
    m = make("structured", 42).fit(table_fn())
    bad = [k for k, v in m.net.state_dict().items() if not torch.isfinite(v).all()]
    print(f"{path.name}: {'NON-FINITE ' + str(bad) if bad else 'finite'}", flush=True)
    m.save(path)


def score_vitaldb(seg, models):
    torch.set_num_threads(1)
    ecg_t, ppg_t = seg.ecg_times_s, seg.ppg_times_s
    if not pieces(ppg_t):
        return []
    bad = {}

    def mask(ii):
        key = (ii[0], ii[-1])
        if key not in bad:
            bad[key] = ~clean_ibi_nan(np.diff(ecg_t[ii]) * 1000)[1]
        return bad[key]

    ref = pooled([np.where(mask(ii), np.nan, np.diff(ecg_t[ii]) * 1000) for ii in pieces(ppg_t)])
    out = []
    for name, path in models.items():
        got = posterior(StructuredV2.load(path), ppg_t, mask)
        out.append({"segment": seg.name, "train": name, "err_rmssd_ms": got["rmssd_ms"] - ref["rmssd_ms"],
                    "abs_err_rmssd_ms": abs(got["rmssd_ms"] - ref["rmssd_ms"]),
                    "abs_err_sdnn_ms": abs(got["sdnn_ms"] - ref["sdnn_ms"]), "ref_rmssd_ms": ref["rmssd_ms"]})
    return out


def score_wearable(rec, v, path):
    torch.set_num_threads(1)
    return [r for r in wearable_rows(rec, v, "pooled_bal", StructuredV2.load(path)) if r["hrv_from"] == "posterior"]


def main():
    t0 = time.time()
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    segs = load_cohort(NOISY)
    folds = np.zeros(len(segs), int)
    for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
        folds[te] = k
    recs = wearable_records()
    wear_all = noisy_runs_table([v["seg"] for v in recs.values()])
    vit_fold = {k: noisy_runs_table([s for s, f in zip(segs, folds) if f != k]) for k in range(5)}
    vit_all = noisy_runs_table(segs)
    print(f"runs: VitalDB {vit_all.case.nunique()}, wearable {wear_all.case.nunique()}", flush=True)

    jobs = [(OUT / "models" / "wearable_all.pt", lambda: wear_all)]
    for k in range(5):
        jobs.append((OUT / "models" / f"pooled_f{k}.pt", lambda k=k: pd.concat([vit_fold[k][wear_all.columns], wear_all], ignore_index=True)))
        jobs.append((OUT / "models" / f"pooled_bal_f{k}.pt", lambda k=k: balanced(vit_fold[k], wear_all)[0]))
    for s in subjects_of(recs):
        wl = noisy_runs_table([v["seg"] for r, v in recs.items() if r.split("_")[0] != s])
        jobs.append((OUT / "models" / f"pooled_bal_loso_{s}.pt", lambda wl=wl: balanced(vit_all, wl)[0]))
    print(f"wearable replication factor {balanced(vit_all, wear_all)[1]}; {sum(not p.exists() for p, _ in jobs)} models to train", flush=True)
    Parallel(n_jobs=JOBS)(delayed(fit_save)(p, fn) for p, fn in jobs)
    print(f"trained ({time.time() - t0:.0f} s)", flush=True)

    vf = OUT / "vitaldb_by_window.csv"
    if not vf.exists():
        rows = Parallel(n_jobs=JOBS)(delayed(score_vitaldb)(s, {
            "vitaldb": CV / "models" / f"f{k}_structured_s42.pt", "wearable": OUT / "models" / "wearable_all.pt",
            "pooled": OUT / "models" / f"pooled_f{k}.pt", "pooled_bal": OUT / "models" / f"pooled_bal_f{k}.pt"})
            for s, k in zip(segs, folds))
        pd.DataFrame(sum(rows, [])).to_csv(vf, index=False)
    V = pd.read_csv(vf)
    if V[V.train == "pooled_bal"].err_rmssd_ms.notna().sum() == 0:      # rescore only the retrained balanced models
        rows = Parallel(n_jobs=JOBS)(delayed(score_vitaldb)(s, {"pooled_bal": OUT / "models" / f"pooled_bal_f{k}.pt"})
                                     for s, k in zip(segs, folds))
        pd.concat([V[V.train != "pooled_bal"], pd.DataFrame(sum(rows, []))]).to_csv(vf, index=False)
    wf = OUT / "wearable_by_record.csv"
    if not wf.exists():
        rows = Parallel(n_jobs=JOBS)(delayed(score_wearable)(r, v, OUT / "models" / f"pooled_bal_loso_{r.split('_')[0]}.pt")
                                     for r, v in recs.items())
        pd.DataFrame(sum(rows, [])).to_csv(wf, index=False)
    print(f"scored ({time.time() - t0:.0f} s)", flush=True)
    report()


def report():
    pd.set_option("display.width", 200, "display.float_format", "{:.2f}".format)
    V = pd.read_csv(OUT / "vitaldb_by_window.csv")
    info = pd.read_csv(CV / "by_window.csv").drop_duplicates("segment").set_index("segment")
    unint = set(info.index[(info.n_runs == 1) & (info.coverage >= 0.95)])
    V["subset"] = np.where(V.segment.isin(unint), "uninterrupted", "other")
    print("\n== VitalDB less strict (patient-level CV): RMSSD error (ms)")
    for sub, x in [("all", V), ("uninterrupted", V[V.subset == "uninterrupted"])]:
        t = x.groupby("train").agg(mean_abs=("abs_err_rmssd_ms", "mean"), median_abs=("abs_err_rmssd_ms", "median"),
                                   median_signed=("err_rmssd_ms", "median"),
                                   overest_pct=("err_rmssd_ms", lambda e: 100 * np.mean(e > 0)),
                                   sdnn_mean_abs=("abs_err_sdnn_ms", "mean"), n=("segment", "size"))
        base = x[x.train == "vitaldb"].set_index("segment").abs_err_rmssd_ms
        t["p_vs_vitaldb"] = [np.nan if k == "vitaldb" else
                             wilcoxon(*pd.concat([x[x.train == k].set_index("segment").abs_err_rmssd_ms, base], axis=1).dropna().T.to_numpy()).pvalue
                             for k in t.index]
        print(f"-- {sub}\n{t.reindex(['vitaldb', 'wearable', 'pooled', 'pooled_bal']).to_string()}")
    W = pd.read_csv(SPO / "wearable_by_record.csv")
    W = W[(W.input == "pleth2") & (W.hrv_from == "posterior")].replace({"setting": {"vitaldb+wearable": "pooled"}})
    W = pd.concat([W, pd.read_csv(OUT / "wearable_by_record.csv")])
    print("\n== wearable (leave one subject out): RMSSD error (ms), median over records")
    t = W.groupby(["setting", "activity"]).agg(abs=("abs_err_rmssd_ms", "median"), signed=("err_rmssd_ms", "median")).unstack()
    t["all_abs"] = W.groupby("setting").abs_err_rmssd_ms.median()
    print(t.reindex(["vitaldb", "wearable", "pooled", "pooled_bal"]).to_string())
    wb = W[W.setting == "wearable"].set_index("record").abs_err_rmssd_ms
    for k in ("pooled", "pooled_bal", "vitaldb"):
        j = pd.concat([W[W.setting == k].set_index("record").abs_err_rmssd_ms, wb], axis=1).dropna()
        print(f"   {k} vs wearable-only: p={wilcoxon(j.iloc[:, 0], j.iloc[:, 1]).pvalue:.2g} (n={len(j)})")


if __name__ == "__main__":
    main()
