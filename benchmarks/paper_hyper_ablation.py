#!/usr/bin/env python3
"""How much parameter map does the theory (PAW) filter need?  Ablation of the hypernetwork z -> theta.

Every variant keeps the filter, the posterior HRV and the training loss of ppg2ecg.theory.TheoryFilter and changes
only the map from the six PPG statistics z to the five parameters theta = (a1, a2, log q, log sigma^2, beta):

    fixed        theta = theta_0 for every window (no adaptation)                       5 parameters
    scale-lin    only log q and log sigma^2 adapt, linear in z                         19
    sigma-lin    only log sigma^2 adapts, linear in z                                  12
    linear       all five adapt, linear in z                                           40
    lin-2        all five, linear in two statistics (log RMSSD, lag-1 autocorr. of differences)   20
    h4 / h8      6-4-5 / 6-8-5 tanh network                                          58 / 106
    h16          6-16-5, the published model                                          202

Protocol as the paper: patient 5-fold CV on the less strict VitalDB cohort (noisy_runs_table labels, seed 42),
    less strict  held-out windows end to end (vitaldb_one of theory_frequency.py, posterior HRV), by rhythm group
    strict       strict windows scored by the fold model that never saw their patient (paper_strict.py), else the
                 model trained on the whole less strict cohort
    PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper PYTHONPATH="src;benchmarks" python benchmarks/paper_hyper_ablation.py
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold
from torch import nn

from devmodels import NOISY, RESULTS, dev_table
from ppg2ecg import theory
from ppg2ecg.dataset import load_cohort
from ppg2ecg.evaluation import POSTERIOR_STAGE, score_predictions
from ppg2ecg.hrv import hrv_metrics
from ppg2ecg.pipeline import correct_beat_times, posterior_hrv
from train_cnn_on_noisy import noisy_runs_table
from vitaldb_cv_e2e import detections, nn_edit

OUT = RESULTS / "paper" / "hyper_ablation"
K = ["rmssd_ms", "sdnn_ms", "lf_power_ms2", "hf_power_ms2", "lf_hf_ratio"]
# variant: (hidden units or 0 for linear or None for fixed, adapted outputs, input statistics)
VARIANTS = {
    "fixed": (None, range(5), range(6)),
    "sigma-lin": (0, [3], range(6)),
    "scale-lin": (0, [2, 3], range(6)),
    "lin-2": (0, range(5), [2, 4]),
    "linear": (0, range(5), range(6)),
    "h4": (4, range(5), range(6)),
    "h8": (8, range(5), range(6)),
    "h16": (16, range(5), range(6)),
}


class Map(nn.Module):
    """z (standardised, 6) -> theta offset (5) with the given structure; zero at initialisation."""

    def __init__(self, hidden, outs, ins):
        super().__init__()
        self.outs, self.ins = list(outs), list(ins)
        if hidden is None:
            self.net = None
            return
        ni, no = len(self.ins), len(self.outs)
        self.net = nn.Linear(ni, no) if hidden == 0 else nn.Sequential(nn.Linear(ni, hidden), nn.Tanh(),
                                                                      nn.Linear(hidden, no))
        last = self.net if hidden == 0 else self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, z):
        """z (..., 6) -> theta offset (..., 5): one window or a batch."""
        out = torch.zeros(z.shape[:-1] + (5,), dtype=z.dtype)
        if self.net is None:
            return out
        out[..., self.outs] = self.net(z[..., self.ins])
        return out


def model(variant, seed=42):
    hidden, outs, ins = VARIANTS[variant]

    class Net(theory.TheoryNet):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.hyper = Map(hidden, outs, ins)

    theory.TheoryNet = Net                     # TheoryFilter.fit builds theory.TheoryNet
    return theory.TheoryFilter(slow=True, gamma=1.0, rmssd_weight=2.0, post_loss=True, seed=seed, threads=1,
                               loss="posterior")       # the ablation is of the posterior-loss model (Table S1)


def n_params(m):
    return sum(p.numel() for n, p in m.net.named_parameters() if n != "log_gamma")


def lessstrict_rows(m, name):
    fs, R, P, C = detections(name)
    if len(R) < 60 or len(P) < 60:
        return []
    nn_ = nn_edit(np.diff(R) / fs * 1000)
    odd = ~(np.nan_to_num(C, nan=0.0) >= 0.85)
    nn_[odd[1:] | odd[:-1]] = np.nan
    ref = hrv_metrics(R[1:] / fs, nn_)
    pct = 100 * np.mean(~np.isfinite(nn_))
    h = correct_beat_times(m, P / fs, post="clean").hrv()
    return [{"data": "less strict", "unit": name, "group": "sinus" if pct < 5 else "ectopy" if pct < 20 else "irregular",
             **{f"err_{q}": h[q] - ref[q] for q in K}}]


def job(variant, k, train_names, test_names, strict_te):
    t0 = time.time()
    segs = {s.name: s for s in load_cohort(NOISY)}
    m = model(variant).fit(noisy_runs_table([segs[n] for n in train_names]))
    rows = sum((lessstrict_rows(m, n) for n in test_names), [])
    post = {}
    for case, g in strict_te.groupby("case", sort=False):
        t = g.ppg_time_s.to_numpy(float)
        post[case] = posterior_hrv(m, t, np.zeros(len(t), int))
    if len(strict_te):
        for r in score_predictions(strict_te, m.predict_table(strict_te), "theory", posterior=post):
            if r["stage"] == POSTERIOR_STAGE:
                rows.append({"data": "strict", "unit": r["case"], "group": "strict",
                             **{f"err_{q}": r.get(f"err_{q}", np.nan) for q in K}})
    th = np.array([m.theta(theory.descriptors(g.ppg_time_s.to_numpy(float)))
                   for _, g in strict_te.groupby("case", sort=False)]) if len(strict_te) else np.zeros((0, 5))
    print(f"  {variant:10s} fold {k:2d}: {len(rows)} windows, {n_params(m)} params, {time.time() - t0:.0f} s", flush=True)
    return [{**r, "variant": variant, "fold": k, "params": n_params(m)} for r in rows], (variant, k, th)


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
    variants = os.environ.get("ABL_VARIANTS", ",".join(VARIANTS)).split(",")
    jobs = []
    for v in variants:
        for k in range(5):
            jobs.append((v, k, folds[k][0], folds[k][1], strict[strict.model_fold == k]))
        jobs.append((v, -1, names, [], strict[strict.model_fold == -1]))
    res = Parallel(n_jobs=int(os.environ.get("ABL_JOBS", os.environ.get("PPG2ECG_JOBS", str(os.cpu_count())))))(delayed(job)(*j) for j in jobs)
    d = pd.DataFrame(sum((r[0] for r in res), []))
    d.to_csv(OUT / "errors.csv", index=False)
    np.savez(OUT / "theta_strict.npz", **{f"{v}_{k}": th for _, (v, k, th) in res})
    report(d)


def wearable_inputs():
    """Per record: ECG reference HRV and gated PPG peaks (as theory_frequency.wearable_one), plus training segment."""
    import wfdb

    from ppg2ecg.detection import detect_ppg_peaks
    from ppg2ecg.quality import ppg_beat_quality
    from ptt_to_vitaldb import PTT
    from structured_posterior import wearable_records

    cache = OUT / "wearable_eval_inputs.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    segs = wearable_records()
    out = {}
    for rec in [ln.strip() for ln in open(PTT / "RECORDS") if ln.strip() and ln.strip() != "s13_walk"]:
        r = wfdb.rdrecord(str(PTT / rec))
        R = np.asarray(wfdb.rdann(str(PTT / rec), "atr").sample, int)
        fs = float(r.fs)
        x = -r.p_signal[:, r.sig_name.index("pleth_2")]
        pk = detect_ppg_peaks(x, fs, polarity="as_recorded")
        valid, _ = ppg_beat_quality(x, fs, pk)
        out[rec] = {"ref": hrv_metrics(R[1:] / fs, nn_edit(np.diff(R) / fs * 1000)), "t": pk / fs, "valid": valid,
                    "seg": segs[rec]["seg"]}
    pd.to_pickle(out, cache)
    return out


def wearable_job(variant, subj, W):
    t0 = time.time()
    if subj == "vitaldb":
        m = model(variant).fit(noisy_runs_table(load_cohort(NOISY)))
        recs = list(W)
    else:
        m = model(variant).fit(noisy_runs_table([v["seg"] for k, v in W.items() if k.split("_")[0] != subj]))
        recs = [k for k in W if k.split("_")[0] == subj]
    rows = []
    for rec in recs:
        v = W[rec]
        h = correct_beat_times(m, v["t"], valid=v["valid"], post="clean").hrv()
        rows.append({"data": f"wearable {'vitaldb' if subj == 'vitaldb' else 'loso'}", "unit": rec,
                     "group": rec.split("_")[1], "variant": variant, "params": n_params(m),
                     **{f"err_{q}": h[q] - v["ref"][q] for q in K}})
    print(f"  wearable {variant:10s} {subj}: {time.time() - t0:.0f} s", flush=True)
    return rows


def main_wearable():
    W = wearable_inputs()
    variants = os.environ.get("ABL_VARIANTS", ",".join(VARIANTS)).split(",")
    subs = sorted({k.split("_")[0] for k in W}, key=lambda s: int(s[1:]))
    jobs = [(v, "vitaldb") for v in variants] + [(v, s) for v in variants for s in subs]
    res = Parallel(n_jobs=int(os.environ.get("ABL_JOBS", os.environ.get("PPG2ECG_JOBS", str(os.cpu_count())))))(delayed(wearable_job)(v, s, W) for v, s in jobs)
    d = pd.DataFrame(sum(res, []))
    d.to_csv(OUT / "errors_wearable.csv", index=False)
    report_wearable(d)


def report_wearable(d=None):
    from scipy.stats import wilcoxon

    d = pd.read_csv(OUT / "errors_wearable.csv") if d is None else d
    pd.set_option("display.width", 250, "display.float_format", "{:.2f}".format)
    for data in ("wearable loso", "wearable vitaldb"):
        x = d[d.data == data]
        t = x.assign(a=x.err_rmssd_ms.abs()).pivot_table(index=["variant"], columns="group", values="a",
                                                          aggfunc="median")
        t["all"] = x.assign(a=x.err_rmssd_ms.abs()).groupby("variant").a.median()
        t["lf_hf_all"] = x.assign(a=x.err_lf_hf_ratio.abs()).groupby("variant").a.median()
        t["params"] = x.groupby("variant").params.first()
        P = x.pivot_table(index="unit", columns="variant", values="err_rmssd_ms").abs()
        t["p_vs_h16"] = {v: (wilcoxon(*P[["h16", v]].dropna().to_numpy().T).pvalue if v != "h16" else np.nan)
                         for v in t.index}
        t["n"] = len(P)
        print(f"\n== {data}: median |RMSSD error| (ms) by activity")
        print(t.sort_values("params").to_string())


def report(d=None):
    from scipy.stats import wilcoxon

    d = pd.read_csv(OUT / "errors.csv") if d is None else d
    pd.set_option("display.width", 250, "display.float_format", "{:.3f}".format)
    for data, groups in (("strict", ["strict"]), ("less strict", ["sinus", "ectopy", "irregular"])):
        for g in groups:
            x = d[(d.data == data) & (d.group == g)]
            stat = "mean" if data == "strict" else "median"
            t = x.groupby("variant").agg(params=("params", "first"), n=("unit", "nunique"),
                                         **{q: (f"err_{q}", (lambda v: np.nanmean(np.abs(v))) if stat == "mean"
                                                else (lambda v: np.nanmedian(np.abs(v)))) for q in K},
                                         rmssd_bias=("err_rmssd_ms", "median"))
            t = t.sort_values("params")
            ref = x[x.variant == "h16"].set_index("unit")
            p = {}
            for v in t.index:
                o = x[x.variant == v].set_index("unit")
                u = ref.index.intersection(o.index)
                a, b = ref.loc[u, "err_rmssd_ms"].abs(), o.loc[u, "err_rmssd_ms"].abs()
                ok = np.isfinite(a) & np.isfinite(b)
                p[v] = wilcoxon(a[ok], b[ok]).pvalue if v != "h16" and ok.sum() > 10 else np.nan
            t["p_rmssd_vs_h16"] = pd.Series(p)
            print(f"\n== {data} / {g}: {stat} |error|")
            print(t.to_string())


if __name__ == "__main__":
    import sys

    main_wearable() if "wearable" in sys.argv[1:] else main()
