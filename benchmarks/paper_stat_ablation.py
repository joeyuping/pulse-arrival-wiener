#!/usr/bin/env python3
"""Which window statistics should the PAW parameter map read?  Ablation of the input statistics z.

The paper model reads the six statistics of the calibrated linear model (ppg2ecg.calibrated.descriptors). Here the
map z -> theta stays linear (theta = theta_0 + W z~ + b) and the filter, loss (spectral, the paper model) and
training are unchanged; only z changes. Suites derived from the measurement model, whose PPG interval spectrum is
    P(f) = q / |1 - a1 e^{-i w} - a2 e^{-2 i w}|^2 + 4 sigma^2 sin^2(pi f),   f in cycles per beat:

    paper6   the six statistics of the paper                                                     (6)
    paper5   without log(RMSSD/SD) (= log RMSSD - log SD, redundant in a linear map)              (5)
    acov     median IBI, log SD, lag-1..3 autocorrelations of the IBIs: the interval
             autocovariance at lags 0-3, where white jitter adds 2 s2, -s2, 0, 0                (5)
    band5    median IBI, log mean periodogram power in 5 equal beat-frequency bands
             (0-0.1, ..., 0.4-0.5 cycles/beat); the top band is dominated by the jitter          (6)
    band8    median IBI, 7 bands of width 1/14                                                    (8)
    whittle  median IBI, Whittle maximum-likelihood estimates of the filter's own parameters
             (tanh^-1 r1, tanh^-1 r2, log q, log sigma^2), log power of the lowest band           (6)
    minimal  median IBI, log SD, log RMSSD, lag-1 autocorrelation of the IBI differences          (4)
    paper_band  paper5 + the five band powers of band5                                            (10)
    scalefree   median IBI, lag-1 autocorrelations of the IBIs and of their differences, log(RMSSD/SD): the
                filter is invariant to scaling all fluctuations, so the map needs no absolute scale          (4)
    paper_eiv / scalefree_eiv   the same plus the logit of the jitter fraction from an errors-in-variables AR(2)
                fit (paper_jitter_estimators.eiv), which needs no training population                 (7 / 5)

Protocols (as paper_hyper_ablation.py):
    VitalDB   patient 5-fold CV on the less strict cohort; less strict windows end to end by rhythm; strict windows
              scored by the fold model that never saw their patient (Table 3, strict-cohort protocol)
    wearable  leave one subject out on the Pulse Transit Time recordings, and the model trained on all of VitalDB

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper_nk python benchmarks/paper_stat_ablation.py [vitaldb|wearable|report]
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize

from ppg2ecg.calibrated import descriptors as paper_descriptors

K = ["rmssd_ms", "sdnn_ms", "lf_power_ms2", "hf_power_ms2", "lf_hf_ratio"]
NFFT_MIN = 64


def _ibi(t_s):
    return np.diff(np.asarray(t_s, float)) * 1000.0


def _periodogram(ibi):
    """Hann-tapered periodogram of the mean-removed IBIs, normalised so that E[I(f)] = S(f) (two-sided density in
    cycles per beat, the normalisation of ppg2ecg.theory). Zero-padded to NFFT_MIN for short windows."""
    x = ibi - ibi.mean()
    w = np.hanning(len(x)) if len(x) > 2 else np.ones(len(x))
    n = max(len(x), NFFT_MIN)
    X = np.fft.rfft(w * x, n)
    return np.fft.rfftfreq(n), np.abs(X) ** 2 / max(np.sum(w ** 2), 1e-9)


def _band_logs(f, p, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (f > lo) & (f <= hi) if lo > 0 else (f > 0) & (f <= hi)
        out.append(np.log(np.mean(p[sel]) + 1e-3) if sel.any() else np.log(np.mean(p[1:]) + 1e-3))
    return out


def _ac(v, lag):
    if len(v) <= lag + 2 or np.std(v) == 0:
        return 0.0
    v = v - v.mean()
    return float(np.sum(v[:-lag] * v[lag:]) / np.sum(v * v))


def s_paper5(t_s):
    return paper_descriptors(t_s)[:5]


def s_acov(t_s):
    ibi = _ibi(t_s)
    if len(ibi) < 6:
        return np.zeros(5)
    return np.array([np.median(ibi) / 1000, np.log(max(np.std(ibi, ddof=1), 1e-3)),
                     _ac(ibi, 1), _ac(ibi, 2), _ac(ibi, 3)])


def s_band(t_s, nb=5):
    ibi = _ibi(t_s)
    if len(ibi) < 6:
        return np.zeros(nb + 1)
    f, p = _periodogram(ibi)
    return np.array([np.median(ibi) / 1000] + _band_logs(f, p, np.linspace(0, 0.5, nb + 1)))


def s_band8(t_s):
    return s_band(t_s, 7)


def _whittle_fit(ibi):
    f, p = _periodogram(ibi)
    sel = f > 0
    f, p = f[sel], p[sel]
    s2 = np.sin(np.pi * f) ** 2
    z1, z2 = np.exp(-2j * np.pi * f), np.exp(-4j * np.pi * f)
    v = max(np.var(ibi), 1e-2)

    def nll(th):
        r1, r2 = np.tanh(th[0]), np.tanh(th[1])
        a1, a2 = r1 * (1 - r2), r2
        S = np.exp(th[2]) / np.abs(1 - a1 * z1 - a2 * z2) ** 2 + 4 * np.exp(th[3]) * s2 + 1e-6
        return float(np.mean(np.log(S) + p / S))

    lv = np.log(v)
    best = None
    for x0 in ([1.0, 0.0, lv - 2, lv - 2], [0.3, -0.2, lv - 1, lv - 3], [1.5, 0.3, lv - 3, lv - 1.5]):
        r = minimize(nll, x0, method="L-BFGS-B",
                     bounds=[(-3, 3), (-3, 3), (lv - 12, lv + 3), (lv - 12, lv + 3)])
        if best is None or r.fun < best.fun:
            best = r
    return best.x, f, p


def s_whittle(t_s):
    ibi = _ibi(t_s)
    if len(ibi) < 8:
        return np.zeros(6)
    th, f, p = _whittle_fit(ibi)
    low = np.log(np.mean(p[f <= 0.1]) + 1e-3) if np.any(f <= 0.1) else np.log(np.mean(p) + 1e-3)
    return np.array([np.median(ibi) / 1000, th[0], th[1], th[2], th[3], low])


def s_minimal(t_s):
    z = paper_descriptors(t_s)
    return z[[0, 1, 2, 4]]


def s_scalefree(t_s):
    """The paper statistics without the two that carry the absolute scale of the variability (log SD, log RMSSD):
    sigma^2/q, and with it the filter, is invariant to scaling all fluctuations by a common factor."""
    return paper_descriptors(t_s)[[0, 3, 4, 5]]


def s_paper_band(t_s):
    return np.concatenate([s_paper5(t_s), s_band(t_s)[1:]])


def _eiv_logit(t_s):
    """logit of the jitter fraction from the errors-in-variables AR(2) fit (paper_jitter_estimators.eiv)."""
    from paper_jitter_estimators import eiv
    ibi = _ibi(t_s)
    if len(ibi) < 30:
        return 0.0
    s2 = eiv(ibi)[3]
    w = float(np.clip(6 * s2 / np.mean(np.diff(ibi) ** 2), 0.01, 0.99))
    return np.log(w / (1 - w))


def s_paper_eiv(t_s):
    return np.r_[paper_descriptors(t_s), _eiv_logit(t_s)]


def s_scalefree_eiv(t_s):
    return np.r_[s_scalefree(t_s), _eiv_logit(t_s)]


SUITES = {"paper6": paper_descriptors, "paper5": s_paper5, "acov": s_acov, "band5": s_band, "band8": s_band8,
          "whittle": s_whittle, "minimal": s_minimal,
          "paper_band": s_paper_band, "scalefree": s_scalefree, "paper_eiv": s_paper_eiv,
          "scalefree_eiv": s_scalefree_eiv}


def model(suite, seed=42):
    """The paper model (ppg2ecg.mixed_training 'structured', spectral loss) with the statistics of ``suite``."""
    import torch
    from torch import nn

    from ppg2ecg import theory

    fn = SUITES[suite]
    nz = len(fn(np.cumsum(np.full(100, 0.8)) + 0.001 * np.sin(np.arange(100))))
    theory.descriptors = fn                    # TheoryFilter._prep and params() read the module-level name

    class Net(theory._BaseNet if hasattr(theory, "_BaseNet") else theory.TheoryNet):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.hyper = nn.Sequential(nn.Linear(nz, 5))
            nn.init.zeros_(self.hyper[-1].weight)
            nn.init.zeros_(self.hyper[-1].bias)

    if not hasattr(theory, "_BaseNet"):
        theory._BaseNet = theory.TheoryNet
    theory.TheoryNet = Net
    torch.set_num_threads(1)
    return theory.TheoryFilter(seed=seed, slow=True, gamma=1.0, rmssd_weight=2.0, post_loss=True, threads=1)


def n_params(m):
    return sum(p.numel() for n, p in m.net.named_parameters() if n != "log_gamma")


# ----------------------------------------------------------------------------------------------- VitalDB
def vitaldb_job(suite, k, train_names, test_names, strict_te):
    from devmodels import NOISY
    from paper_hyper_ablation import lessstrict_rows
    from ppg2ecg.dataset import load_cohort
    from ppg2ecg.evaluation import POSTERIOR_STAGE, score_predictions
    from ppg2ecg.pipeline import posterior_hrv
    from train_cnn_on_noisy import noisy_runs_table

    t0 = time.time()
    segs = {s.name: s for s in load_cohort(NOISY)}
    m = model(suite).fit(noisy_runs_table([segs[n] for n in train_names]))
    rows = sum((lessstrict_rows(m, n) for n in test_names), [])
    if len(strict_te):
        post = {}
        for case, g in strict_te.groupby("case", sort=False):
            t = g.ppg_time_s.to_numpy(float)
            post[case] = posterior_hrv(m, t, np.zeros(len(t), int))
        for r in score_predictions(strict_te, m.predict_table(strict_te), "theory", posterior=post):
            if r["stage"] == POSTERIOR_STAGE:
                rows.append({"data": "strict", "unit": r["case"], "group": "strict",
                             **{f"err_{q}": r.get(f"err_{q}", np.nan) for q in K}})
    print(f"  {suite:8s} fold {k:2d}: {len(rows)} windows, {n_params(m)} params, {time.time() - t0:.0f} s", flush=True)
    return [{**r, "suite": suite, "fold": k, "params": n_params(m)} for r in rows]


def main_vitaldb(out, suites, jobs):
    from sklearn.model_selection import GroupKFold

    from devmodels import NOISY, dev_table
    from ppg2ecg.dataset import load_cohort

    segs = load_cohort(NOISY)
    names = np.array([s.name for s in segs])
    fold_of, folds = {}, []
    for k, (tr, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
        fold_of.update({segs[i].subject: k for i in te})
        folds.append((names[tr], names[te]))
    strict = dev_table()
    strict["model_fold"] = strict.subject.map(fold_of).fillna(-1).astype(int)
    js = []
    for s in suites:
        for k in range(5):
            js.append((s, k, folds[k][0], folds[k][1], strict[strict.model_fold == k]))
        if (strict.model_fold == -1).any():
            js.append((s, -1, names, [], strict[strict.model_fold == -1]))
    res = Parallel(n_jobs=jobs)(delayed(vitaldb_job)(*j) for j in js)
    d = pd.DataFrame(sum(res, []))
    f = out / "errors_vitaldb.csv"
    if f.exists():                                   # keep the suites not rerun
        old = pd.read_csv(f)
        d = pd.concat([old[~old.suite.isin(suites)], d], ignore_index=True)
    d.to_csv(f, index=False)


# ---------------------------------------------------------------------------------------------- wearable
def wearable_job(suite, subj, W):
    from devmodels import NOISY
    from ppg2ecg.dataset import load_cohort
    from ppg2ecg.pipeline import correct_beat_times
    from train_cnn_on_noisy import noisy_runs_table

    t0 = time.time()
    if subj == "vitaldb":
        m = model(suite).fit(noisy_runs_table(load_cohort(NOISY)))
        recs = list(W)
    else:
        m = model(suite).fit(noisy_runs_table([v["seg"] for k, v in W.items() if k.split("_")[0] != subj]))
        recs = [k for k in W if k.split("_")[0] == subj]
    rows = []
    for rec in recs:
        v = W[rec]
        h = correct_beat_times(m, v["t"], valid=v["valid"], post="clean").hrv()
        rows.append({"data": f"wearable {'vitaldb' if subj == 'vitaldb' else 'loso'}", "unit": rec,
                     "group": rec.split("_")[1], "suite": suite, "params": n_params(m),
                     **{f"err_{q}": h[q] - v["ref"][q] for q in K}})
    print(f"  wearable {suite:8s} {subj}: {time.time() - t0:.0f} s", flush=True)
    return rows


def main_wearable(out, suites, jobs):
    from paper_hyper_ablation import wearable_inputs

    W = wearable_inputs()
    subs = sorted({k.split("_")[0] for k in W}, key=lambda s: int(s[1:]))
    js = [(s, "vitaldb") for s in suites] + [(s, u) for s in suites for u in subs]
    res = Parallel(n_jobs=jobs)(delayed(wearable_job)(s, u, W) for s, u in js)
    d = pd.DataFrame(sum(res, []))
    f = out / "errors_wearable.csv"
    if f.exists():
        old = pd.read_csv(f)
        d = pd.concat([old[~old.suite.isin(suites)], d], ignore_index=True)
    d.to_csv(f, index=False)


# ------------------------------------------------------------------------------------------------ report
def report(out):
    from scipy.stats import wilcoxon

    pd.set_option("display.width", 250, "display.float_format", "{:.2f}".format)
    frames = [pd.read_csv(p) for p in (out / "errors_vitaldb.csv", out / "errors_wearable.csv") if p.exists()]
    d = pd.concat(frames, ignore_index=True)
    blocks = [("strict", "strict", "mean"), ("less strict", "sinus", "median"), ("less strict", "ectopy", "median"),
              ("less strict", "irregular", "median"), ("wearable loso", None, "median"),
              ("wearable vitaldb", None, "median")]
    for data, grp, stat in blocks:
        x = d[(d.data == data) & ((d.group == grp) if grp else True)]
        if x.empty:
            continue
        agg = (lambda v: np.nanmean(np.abs(v))) if stat == "mean" else (lambda v: np.nanmedian(np.abs(v)))
        t = x.groupby("suite").agg(params=("params", "first"), n=("unit", "nunique"),
                                   **{q.split("_")[0]: (f"err_{q}", agg) for q in K},
                                   rmssd_bias=("err_rmssd_ms", "median"))
        if data.startswith("wearable"):
            for a in ("sit", "walk", "run"):
                t[f"rmssd_{a}"] = x[x.group == a].groupby("suite").err_rmssd_ms.apply(lambda v: np.nanmedian(np.abs(v)))
        P = x.pivot_table(index="unit", columns="suite", values="err_rmssd_ms").abs()
        t["p_vs_paper6"] = {s: (wilcoxon(*P[["paper6", s]].dropna().to_numpy().T).pvalue
                                if s != "paper6" and "paper6" in P and len(P[["paper6", s]].dropna()) > 10 else np.nan)
                            for s in t.index}
        print(f"\n== {data}{' / ' + grp if grp else ''}: {stat} |error|")
        print(t.to_string())


def main():
    from devmodels import RESULTS

    out = RESULTS / "paper" / "stat_ablation"
    out.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    suites = os.environ.get("ABL_SUITES", ",".join(SUITES)).split(",")
    jobs = int(os.environ.get("ABL_JOBS", os.environ.get("PPG2ECG_JOBS", str(os.cpu_count()))))
    if what in ("all", "vitaldb"):
        main_vitaldb(out, suites, jobs)
    if what in ("all", "wearable"):
        main_wearable(out, suites, jobs)
    report(out)


if __name__ == "__main__":
    main()
