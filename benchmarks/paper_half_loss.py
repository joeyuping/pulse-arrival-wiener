#!/usr/bin/env python3
"""Train the theory (PAW) filter so that its square-root-Wiener (G^1/2) beat train is itself an unbiased HRV source.

Loss = Huber(MMSE beat-time deviation) + rmssd_weight x |RMSSD term - ECG RMSSD| / 20 with the RMSSD term
    post   posterior RMSSD of the MMSE estimate (the published loss)
    half   RMSSD of the G^1/2-filtered intervals
    both   both terms (each with the full weight)
for the published 6-16-5 map (h16) and the linear map (linear) of paper_hyper_ablation.py.

Every model is scored three ways: HRV from the MMSE beats, HRV from the G^1/2 beat train, and posterior HRV
(RMSSD/SDNN from the posterior formula, frequency domain from the G^1/2 train), on
    strict        strict windows, fold model that never saw the patient (paper_strict.py), + beat-time RMSE
    less strict   held-out windows end to end vs the NN-edited ECG (theory_frequency.vitaldb_one), by rhythm group
    wearable      leave-one-subject-out on the 22 adults (pleth_2, validity gate)   [argument "wearable"]
    PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper PYTHONPATH="src;benchmarks" python benchmarks/paper_half_loss.py [wearable]
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold
from torch import nn

import paper_hyper_ablation as A
from devmodels import NOISY, RESULTS, dev_table
from ppg2ecg import theory
from ppg2ecg.dataset import load_cohort
from ppg2ecg.hrv import hrv_metrics
from ppg2ecg.ibi import clean_ibi
from ppg2ecg.pipeline import MIN_RUN, WINDOW_S, posterior_hrv, split_runs, window_ids
from train_cnn_on_noisy import noisy_runs_table
from vitaldb_cv_e2e import detections, nn_edit

OUT = RESULTS / "paper" / "half_loss"
K = ["rmssd_ms", "sdnn_ms", "lf_power_ms2", "hf_power_ms2", "lf_hf_ratio", "lf_norm_pct"]
LOSSES = ("post", "half", "both")
ARCHS = ("h16", "linear")


class HalfLossFilter(theory.TheoryFilter):
    def __init__(self, loss="half", **kw):
        super().__init__(**kw)
        self.loss = loss

    def _loss_terms(self):
        """RMSSD terms of the loss (ppg2ecg.theory.TheoryFilter._fit_fast trains with them)."""
        return {"post": {"post"}, "half": {"half"}, "both": {"post", "half"}}[self.loss]


def make(arch, loss, seed=42):
    A.model(arch)                                   # installs the map structure as theory.TheoryNet
    return HalfLossFilter(loss=loss, slow=True, gamma=1.0, rmssd_weight=2.0, post_loss=True, seed=seed, threads=1)


def three_ways(m, t, valid=None, ref=None):
    """{method: HRV dict} for one recording: MMSE beats, G^1/2 beat train, posterior, end to end over runs."""
    run_id = split_runs(t, MIN_RUN, valid=valid) if valid is not None else split_runs(t, MIN_RUN)
    mmse, half = np.full(len(t) - 1, np.nan), np.full(len(t) - 1, np.nan)
    for r in np.unique(run_id[run_id >= 0]):
        idx = np.flatnonzero(run_id == r)
        wid = window_ids(t[idx], WINDOW_S)
        for w in np.unique(wid):
            ii = idx[wid == w]
            if len(ii) < 10:
                continue
            cor, _, _ = m.posterior_parts(t[ii])
            mmse[ii[:-1]] = clean_ibi(cor)
            half[ii[:-1]] = clean_ibi(m.spectral_ibi(t[ii]))
    p = posterior_hrv(m, t, run_id)
    post = {**hrv_metrics(t[1:], half), "rmssd_ms": p["rmssd_ms"], "sdnn_ms": p["sdnn_ms"]}
    return {"MMSE beats": hrv_metrics(t[1:], mmse), "G^1/2 beats": hrv_metrics(t[1:], half), "posterior": post}


def rows_for(out, ref, **meta):
    return [{**meta, "method": lab, **{f"err_{q}": h[q] - ref[q] for q in K}} for lab, h in out.items()]


def job(arch, loss, k, train_names, test_names, strict_te):
    t0 = time.time()
    segs = {s.name: s for s in load_cohort(NOISY)}
    m = make(arch, loss).fit(noisy_runs_table([segs[n] for n in train_names]))
    rows = []
    for name in test_names:
        fs, R, P, C = detections(name)
        if len(R) < 60 or len(P) < 60:
            continue
        nn_ = nn_edit(np.diff(R) / fs * 1000)
        odd = ~(np.nan_to_num(C, nan=0.0) >= 0.85)
        nn_[odd[1:] | odd[:-1]] = np.nan
        pct = 100 * np.mean(~np.isfinite(nn_))
        grp = "sinus" if pct < 5 else "ectopy" if pct < 20 else "irregular"
        rows += rows_for(three_ways(m, P / fs), hrv_metrics(R[1:] / fs, nn_), data="less strict", unit=name, group=grp)
    if len(strict_te):
        pred = m.predict_table(strict_te)
        for case, g in strict_te.assign(pred=pred).groupby("case", sort=False):
            e, t = g.ecg_time_s.to_numpy(float), g.ppg_time_s.to_numpy(float)
            y = g.deviation_ms.to_numpy() - g.deviation_ms.mean()
            rmse = float(np.sqrt(np.mean((g.pred.to_numpy() - g.pred.mean() - y) ** 2)))
            rows += [{**r, "beat_rmse_ms": rmse} for r in
                     rows_for(three_ways(m, t), hrv_metrics(e[1:], np.diff(e) * 1000), data="strict", unit=case,
                              group="strict")]
    print(f"  {arch:6s} {loss:4s} fold {k:2d}: {time.time() - t0:.0f} s", flush=True)
    return [{**r, "arch": arch, "loss": loss, "fold": k} for r in rows]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    segs = load_cohort(NOISY)
    names = np.array([s.name for s in segs])
    fold_of, folds = {}, []
    for k, (tr, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
        fold_of.update({segs[i].subject: k for i in te})
        folds.append((names[tr], names[te]))
    strict = dev_table()
    strict["model_fold"] = strict.subject.map(fold_of).fillna(-1).astype(int)
    jobs = [(a, l, k, *(folds[k] if k >= 0 else (names, [])), strict[strict.model_fold == k])
            for a in ARCHS for l in LOSSES for k in range(-1, 5)]
    res = Parallel(n_jobs=int(os.environ.get("HL_JOBS", os.environ.get("PPG2ECG_JOBS", str(os.cpu_count())))))(delayed(job)(*j) for j in jobs)
    d = pd.DataFrame(sum(res, []))
    d.to_csv(OUT / "errors.csv", index=False)
    report(d)


def wearable_job(arch, loss, subj, W):
    m = make(arch, loss).fit(noisy_runs_table([v["seg"] for k, v in W.items() if k.split("_")[0] != subj]))
    rows = []
    for rec in (k for k in W if k.split("_")[0] == subj):
        v = W[rec]
        rows += rows_for(three_ways(m, v["t"], valid=v["valid"]), v["ref"], data="wearable", unit=rec,
                         group=rec.split("_")[1])
    return [{**r, "arch": arch, "loss": loss} for r in rows]


def main_wearable():
    W = A.wearable_inputs()
    subs = sorted({k.split("_")[0] for k in W}, key=lambda s: int(s[1:]))
    res = Parallel(n_jobs=int(os.environ.get("HL_JOBS", os.environ.get("PPG2ECG_JOBS", str(os.cpu_count())))))(
        delayed(wearable_job)(a, l, s, W) for a in ARCHS for l in LOSSES for s in subs)
    d = pd.DataFrame(sum(res, []))
    d.to_csv(OUT / "errors_wearable.csv", index=False)
    report(d)


def report(d=None):
    if d is None:
        d = pd.concat([pd.read_csv(p) for p in (OUT / "errors.csv", OUT / "errors_wearable.csv") if p.exists()])
    pd.set_option("display.width", 250, "display.float_format", "{:.2f}".format)
    for (data, grp), x in d.groupby(["data", "group"]):
        if grp in ("ectopy", "irregular"):
            continue
        fn = (lambda v: np.nanmean(np.abs(v))) if data == "strict" else (lambda v: np.nanmedian(np.abs(v)))
        agg = {q: (f"err_{q}", fn) for q in K}
        agg.update(rmssd_bias=("err_rmssd_ms", "median"), lf_hf_bias=("err_lf_hf_ratio", "median"))
        if "beat_rmse_ms" in x and x.beat_rmse_ms.notna().any():
            agg["beat_rmse"] = ("beat_rmse_ms", "mean")
        t = x.groupby(["arch", "loss", "method"]).agg(**agg)
        print(f"\n== {data} / {grp}: {'mean' if data == 'strict' else 'median'} |error|, median signed bias")
        print(t.to_string())


if __name__ == "__main__":
    main_wearable() if "wearable" in sys.argv[1:] else main()
