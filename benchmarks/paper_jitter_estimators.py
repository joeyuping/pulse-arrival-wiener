#!/usr/bin/env python3
"""Label-free estimators of the jitter variance, compared with the learned parameter map.

All estimators target the jitter fraction w = 6 sigma^2 / RMSSD_P^2 of each window (rho = w / (1 - w)); the
plug-in RMSSD is RMSSD_P * sqrt(1 - w). Truth: w from the RMSSD inflation against the paired ECG.

learned    the PAW map (out of sample: VitalDB patient-fold models; wearable leave-one-subject-out models);
           w implied by its AR(2) and sigma^2 (only their ratio matters).
eiv        errors-in-variables AR(2) per window: the jitter changes the interval autocovariance only at lags 0 and 1,
           so AR(2) + white-in-time jitter is fitted to the autocovariance at lags 0..10 by least squares
           (eiv_d: the same fit to the autocovariance of the interval differences).
pooled     shared jitter across windows of one patient (VitalDB: all distinct non-overlapping 5-min windows of a
           case; 'chunks': the same plus each window cut into four ~75-s chunks; wearable: one run cut into
           ~60-beat chunks). With c0, c1 the lag-0/1 autocovariance of the PPG interval differences and the true
           lag-1 autocorrelation r_E assumed common to the patient's windows,
               c1_k = r_E c0_k - (6 r_E + 4) sigma^2,
           so a line through (c0_k, c1_k) gives sigma^2 = -intercept / (6 slope + 4).
pooled_cum causal version: the estimate for window k pools windows 1..k only (k >= 3; earlier windows use eiv).

    PYTHONPATH="src;benchmarks" python benchmarks/paper_jitter_estimators.py [vitaldb|wearable|report]
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import warnings
from scipy.optimize import least_squares

warnings.filterwarnings("ignore", category=RuntimeWarning)
RES = Path(os.environ.get("PPG2ECG_RESULTS", "results")) / "paper" / "jitter_estimators"
RAW = Path(os.environ.get("PPG2ECG_EXTRA_WINDOWS", "data/extra_windows"))   # several windows per VitalDB patient, mode "vitaldb" only
FOLDERS = ["vitaldb_strict_clean_all_v1", "vitaldb_strict_clean_random_interior_all_v1",
           "vitaldb_random_interior_from_strict427_v1", "vitaldb_random_interior_all_v1",
           "vitaldb_random_interior_all_reasonable80_v1", "vitaldb_large_adaptive50", "vitaldb_strict_clean100_v3"]
L = 10


# ----------------------------------------------------------------------------------------------- helpers
def acov(x, lags):
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    return np.array([np.dot(x[: n - k], x[k:]) / n for k in range(lags + 1)])


def ar2_acov(a1, a2, q, lags):
    g0 = q * (1 - a2) / ((1 + a2) * ((1 - a2) ** 2 - a1 ** 2))
    g = [g0, a1 * g0 / (1 - a2)]
    for _ in range(2, lags + 1):
        g.append(a1 * g[-1] + a2 * g[-2])
    return np.array(g[: lags + 1])


def implied_w(a1, a2, q, s2):
    g = ar2_acov(a1, a2, q, 1)
    re = 2 * (g[0] - g[1])                 # mean square successive difference of the AR(2) intervals
    return 6 * s2 / (6 * s2 + re)


def eiv(ip, diff=False):
    """Errors-in-variables AR(2): (a1, a2, q, sigma2) fitted to the autocovariance of the PPG intervals."""
    ip = np.asarray(ip, float)
    return eiv_g(acov(np.diff(ip) if diff else ip, L), diff)


def eiv_g(gP, diff=False):
    """eiv from a given autocovariance gP at lags 0..L (e.g. pooled over several runs)."""
    scale = gP[0]
    jit = np.zeros(L + 1)
    jit[:2] = (2, -1) if not diff else (6, -4)
    if diff:
        jit[2] = 1

    def model(th):
        a2 = np.tanh(th[1])
        a1 = np.tanh(th[0]) * (1 - a2)
        gE = ar2_acov(a1, a2, np.exp(th[2]), L + 1)
        if diff:
            gE = 2 * gE[:-1] - np.r_[gE[1], gE[:-2]] - gE[1:]
        else:
            gE = gE[:-1]
        return gE + np.exp(th[3]) * jit, (a1, a2)

    best = None
    for u0 in (-0.5, 0.0, 0.8, 1.5):
        for v0 in (-0.5, 0.0, 0.5):
            for s0 in (0.05, 0.3, 0.8):
                th0 = [u0, v0, np.log(scale * 0.3), np.log(max(scale * s0 / (6 if diff else 2), 1e-6))]
                r = least_squares(lambda th: np.nan_to_num((model(th)[0] - gP) / scale, nan=1e3, posinf=1e3,
                                                           neginf=-1e3), th0, method="lm", max_nfev=400)
                if best is None or r.cost < best.cost:
                    best = r
    (a1, a2), th = model(best.x)[1], best.x
    return float(a1), float(a2), float(np.exp(th[2])), float(np.exp(th[3]))


def dstats(ip):
    d = np.diff(np.asarray(ip, float))
    c = acov(d, 1)
    return c[0], c[1], float(np.mean(d ** 2))


def pooled_sigma2(c0, c1):
    c0, c1 = np.asarray(c0), np.asarray(c1)
    if len(c0) < 3 or np.ptp(c0) <= 0:
        return np.nan
    slope, icpt = np.polyfit(c0, c1, 1)
    den = 6 * slope + 4
    if den <= 0.05:
        return np.nan
    return float(max(-icpt / den, 0.0))


def window_row(ie, ip):
    re, rp = np.mean(np.diff(ie) ** 2), np.mean(np.diff(ip) ** 2)
    c0, c1, _ = dstats(ip)
    r = {"rmssd_E": np.sqrt(re), "rmssd_P": np.sqrt(rp), "w": (rp - re) / rp, "c0": c0, "c1": c1,
         "r_E": acov(np.diff(ie), 1)[1] / acov(np.diff(ie), 1)[0]}
    for lab, dd in (("eiv", False), ("eiv_d", True)):
        a1, a2, q, s2 = eiv(ip, dd)
        r[f"w_{lab}"] = min(6 * s2 / rp, 0.99)
    r["w_minstat_bound"] = np.nan
    return r


# ----------------------------------------------------------------------------------------------- VitalDB
def vitaldb_windows():
    strict = {p.name.split("_")[0] for p in (RAW / FOLDERS[0]).glob("*.npz")}
    by_case = defaultdict(dict)
    for f in FOLDERS:
        for p in sorted((RAW / f).glob("*.npz")):
            c, s = p.name.split("_")[:2]
            if c in strict:
                by_case[c].setdefault(int(s[5:]), p)
    out = {}
    for c, d in by_case.items():
        keep, last = [], -10 ** 9
        for s in sorted(d):
            if s - last >= 300:
                keep.append((s, d[s]))
                last = s
        out[c] = [(s, x) for s, x in ((s, load_times(p)) for s, p in keep) if x is not None]
    return out


def load_times(p):
    """(ECG times, PPG times, subject) of the longest gap-free matched run of one window file."""
    from ppg2ecg.detection import match_ppg_to_ecg
    with np.load(p, allow_pickle=False) as z:
        fs, e, q = float(z["fs"]), np.asarray(z["ecg_r_idx"], int), np.asarray(z["ppg_peak_idx"], int)
    if len(e) != len(q):
        pr = match_ppg_to_ecg(e, q, fs)
        if len(pr) < 150:
            return None
        e, q = pr[:, 0], pr[:, 1]
    br = np.flatnonzero((np.diff(e) > 1.6 * np.median(np.diff(e))) | (np.diff(q) > 1.6 * np.median(np.diff(q))))
    cuts = np.r_[0, br + 1, len(e)]
    lo, hi = max(zip(cuts[:-1], cuts[1:]), key=lambda t: t[1] - t[0])
    return e[lo:hi] / fs, q[lo:hi] / fs, p.name.split("_")[0]


def run_vitaldb():
    from sklearn.model_selection import GroupKFold

    from devmodels import NOISY
    from ppg2ecg.dataset import load_cohort, subject_of
    from ppg2ecg.theory import TheoryFilter
    from structured_posterior import CV

    segs = load_cohort(NOISY)
    fold_of = {}
    for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
        fold_of.update({segs[i].subject: k for i in te})
    fm = {k: TheoryFilter.load(CV / "models" / f"f{k}_structured_s42.pt") for k in range(5)}
    allm = TheoryFilter.load(CV / "models" / "all_structured_s42.pt")
    cross = TheoryFilter.load(Path(__file__).resolve().parents[1] / "pretrained" / "theory_wearable.pt")
    rows = []
    W = vitaldb_windows()
    for ci, (c, wins) in enumerate(sorted(W.items())):
        for s, (te, tp, subj) in wins:
            if len(te) < 150:
                continue
            ie, ip = np.diff(te) * 1000, np.diff(tp) * 1000
            if np.mean(np.diff(ip) ** 2) <= np.mean(np.diff(ie) ** 2):
                pass
            m = fm.get(fold_of.get(subject_of(int(subj[4:]))), allm)
            p, pc = m.params(tp), cross.params(tp)
            r = {"w_learned_cross": implied_w(pc["a1"], pc["a2"], pc["q"], pc["sigma2"]), "pop": "anesthetized", "subject": c, "start": s, "strict": s == min(x for x, _ in wins) and False,
                 **window_row(ie, ip), "w_learned": implied_w(p["a1"], p["a2"], p["q"], p["sigma2"])}
            # four chunks of this window, for the chunk-pooled estimator
            n = len(ip)
            r["chunks"] = [dstats(ip[j * n // 4:(j + 1) * n // 4])[:2] for j in range(4)]
            rows.append(r)
        if ci % 50 == 0:
            print(ci, len(W), flush=True)
    d = pd.DataFrame(rows)
    strict_starts = {p.name.split("_")[0]: int(p.name.split("_")[1][5:]) for p in (RAW / FOLDERS[0]).glob("*.npz")}
    d["strict"] = [strict_starts.get(c) == s for c, s in zip(d.subject, d.start)]
    add_pooled(d)
    return d


def add_pooled(d, group="subject", order="start"):
    d.sort_values([group, order], inplace=True)
    d["w_pooled"] = np.nan
    d["w_pooled_chunks"] = np.nan
    d["w_pooled_cum"] = np.nan
    for g, idx in d.groupby(group).groups.items():
        sub = d.loc[idx]
        s2 = pooled_sigma2(sub.c0, sub.c1)
        ch = [x for cs in sub.chunks for x in cs]
        s2c = pooled_sigma2([x[0] for x in ch], [x[1] for x in ch])
        d.loc[idx, "w_pooled"] = np.minimum(6 * s2 / sub.rmssd_P ** 2, 0.99)
        d.loc[idx, "w_pooled_chunks"] = np.minimum(6 * s2c / sub.rmssd_P ** 2, 0.99)
        cum = []
        for k in range(len(sub)):
            part = sub.iloc[: k + 1]
            chp = [x for cs in part.chunks for x in cs]
            s2k = pooled_sigma2([x[0] for x in chp], [x[1] for x in chp])
            cum.append(min(6 * s2k / sub.rmssd_P.iloc[k] ** 2, 0.99) if np.isfinite(s2k) else sub.w_eiv.iloc[k])
        d.loc[idx, "w_pooled_cum"] = cum
        d.loc[idx, "k"] = np.arange(1, len(sub) + 1)
        d.loc[idx, "n_windows"] = len(sub)


# ----------------------------------------------------------------------------------------------- wearable
def run_wearable():
    from ppg2ecg.theory import TheoryFilter
    from structured_posterior import OUT as SPO, wearable_records
    from train_cnn_on_noisy import noisy_runs_table

    from structured_posterior import CV
    cross = TheoryFilter.load(CV / "models" / "all_structured_s42.pt")
    recs = wearable_records()
    rows = []
    for rec, v in recs.items():
        subj, act = rec.split("_")[:2]
        m = TheoryFilter.load(SPO / "models" / f"loso_wearable_{subj}.pt")
        try:
            tab = noisy_runs_table([v["seg"]])
        except ValueError:
            continue
        for c, g in tab.groupby("case", sort=False):
            if len(g) < 200:
                continue
            te, tp = g.ecg_time_s.to_numpy(), g.ppg_time_s.to_numpy()
            ie, ip = np.diff(te) * 1000, np.diff(tp) * 1000
            p, pc = m.params(tp), cross.params(tp)
            n = len(ip)
            nc = max(n // 60, 3)
            rows.append({"pop": act, "subject": f"{rec}/{c}", "start": 0, **window_row(ie, ip),
                         "w_learned": implied_w(p["a1"], p["a2"], p["q"], p["sigma2"]),
                         "w_learned_cross": implied_w(pc["a1"], pc["a2"], pc["q"], pc["sigma2"]),
                         "chunks": [dstats(ip[j * n // nc:(j + 1) * n // nc])[:2] for j in range(nc)]})
    d = pd.DataFrame(rows)
    add_pooled(d)
    return d


# ----------------------------------------------------------------------------------------------- report
EST = ["learned", "learned_cross", "eiv", "eiv_d", "pooled", "pooled_chunks", "pooled_cum"]


def score(d):
    out = []
    lr = lambda w: np.log(np.clip(w, 1e-3, 0.99) / (1 - np.clip(w, 1e-3, 0.99)))  # noqa: E731
    for e in EST:
        col = f"w_{e}"
        if col not in d or d[col].isna().all():
            continue
        g = d.dropna(subset=[col])
        g = g[(g.w > 0.01) & (g.w < 0.99)]
        est = g.rmssd_P * np.sqrt(1 - g[col])
        out.append({"estimator": e, "n": len(g), "logrho_bias": float(np.median(lr(g[col]) - lr(g.w))),
                    "logrho_mae": float(np.median(np.abs(lr(g[col]) - lr(g.w)))),
                    "corr_logrho": float(np.corrcoef(lr(g[col]), lr(g.w))[0, 1]),
                    "rmssd_mae": float(np.median(np.abs(est - g.rmssd_E))),
                    "rmssd_bias": float(np.median(est - g.rmssd_E))})
    return pd.DataFrame(out)


def report():
    pd.set_option("display.width", 200)
    for which in ("vitaldb", "wearable"):
        p = RES / f"{which}.pkl"
        if not p.exists():
            continue
        d = pd.read_pickle(p)
        print(f"\n===== {which}: {len(d)} windows, {d.subject.nunique()} units")
        if which == "vitaldb":
            # premise of pooling: is sigma^2 more stable within a patient than the true HRV?
            g = d[(d.n_windows >= 3) & (d.w > 0.01)].copy()
            g["ls2"] = np.log(g.w * g.rmssd_P ** 2 / 6)
            g["lre"] = np.log(g.rmssd_E ** 2)
            wsd = g.groupby("subject")[["ls2", "lre", "r_E"]].std().median()
            tsd = g[["ls2", "lre", "r_E"]].std()
            print("within-patient SD (median) vs total SD:\n", pd.DataFrame({"within": wsd, "total": tsd}).round(3))
            for name, sub in (("all windows", d), ("strict windows", d[d.strict]),
                              ("patients with >=3 windows", d[d.n_windows >= 3]),
                              ("windows k>=3 (causal pooling active)", d[d.k >= 3])):
                print(f"\n-- {name}")
                print(score(sub).round(3).to_string(index=False))
        else:
            for act, sub in d.groupby("pop"):
                print(f"\n-- {act}")
                print(score(sub).round(3).to_string(index=False))


# ------------------------------------------------------------------------------- actual beat trains
def run_trains():
    """RMSSD/SDNN of the HRV beat train (G^1/2) with learned parameters vs with the training-free eiv parameters."""
    from sklearn.model_selection import GroupKFold

    from devmodels import NOISY, STRICT
    from paper_model_figure import apply_gain
    from ppg2ecg.dataset import load_cohort
    from ppg2ecg.theory import TheoryFilter
    from structured_posterior import CV, OUT as SPO, wearable_records
    from train_cnn_on_noisy import noisy_runs_table

    segs = load_cohort(NOISY)
    fold_of = {}
    for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
        fold_of.update({segs[i].subject: k for i in te})
    fm = {k: TheoryFilter.load(CV / "models" / f"f{k}_structured_s42.pt") for k in range(5)}
    vit = TheoryFilter.load(CV / "models" / "all_structured_s42.pt")
    wear = TheoryFilter.load(Path(__file__).resolve().parents[1] / "pretrained" / "theory_wearable.pt")

    def row(pop, unit, te, tp, m_in, m_cross):
        ie, ip = np.diff(te) * 1000, np.diff(tp) * 1000
        r = {"pop": pop, "unit": unit, "rmssd_E": np.sqrt(np.mean(np.diff(ie) ** 2)), "sdnn_E": np.std(ie, ddof=1),
             "rmssd_P": np.sqrt(np.mean(np.diff(ip) ** 2))}
        trains = {"learned": m_in.spectral_ibi(tp), "learned_cross": m_cross.spectral_ibi(tp)}
        for lab, dd in (("eiv", False), ("eiv_d", True)):
            a1, a2, q, s2 = eiv(ip, dd)
            trains[lab] = apply_gain(ip, {"a1": a1, "a2": a2, "q": q, "sigma2": s2}, 0.5)
        for k, x in trains.items():
            r[f"rmssd_{k}"] = np.sqrt(np.mean(np.diff(x) ** 2))
            r[f"sdnn_{k}"] = np.std(x, ddof=1)
        return r

    rows = []
    for sg in load_cohort(STRICT):
        rows.append(row("anesthetized", sg.name, np.asarray(sg.ecg_times_s), np.asarray(sg.ppg_times_s),
                        fm.get(fold_of.get(sg.subject), vit), wear))
    loso = {}
    for rec, v in wearable_records().items():
        subj = rec.split("_")[0]
        loso.setdefault(subj, TheoryFilter.load(SPO / "models" / f"loso_wearable_{subj}.pt"))
        try:
            tab = noisy_runs_table([v["seg"]])
        except ValueError:
            continue
        for c, g in tab.groupby("case", sort=False):
            if len(g) >= 200:
                rows.append(row(rec.split("_")[1], f"{rec}/{c}", g.ecg_time_s.to_numpy(), g.ppg_time_s.to_numpy(),
                                loso[subj], vit))
    d = pd.DataFrame(rows)
    d.to_csv(RES / "trains.csv", index=False)
    report_trains(d)


def report_trains(d=None):
    d = pd.read_csv(RES / "trains.csv") if d is None else d
    out = []
    for pop, g in d.groupby("pop"):
        for k in ("P", "learned", "learned_cross", "eiv", "eiv_d"):
            e = g[f"rmssd_{k}"] - g.rmssd_E
            r = {"pop": pop, "n": len(g), "series": k, "rmssd_mae": np.median(np.abs(e)), "rmssd_bias": np.median(e)}
            if k != "P":
                es = g[f"sdnn_{k}"] - g.sdnn_E
                r.update(sdnn_mae=np.median(np.abs(es)))
            out.append(r)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(out).round(2).to_string(index=False))


# ------------------------------------------------------- training-free filter under the paper protocols
def eiv_filter(base):
    """``base`` (a TheoryFilter) with a1, a2, q, sigma^2 of every window replaced by the errors-in-variables AR(2)
    fit of that window (beta, the slow term, stays the base model's). Nothing is learned from labels except beta."""
    import torch

    class EivFilter(type(base)):
        def _run(self, t_s, th_fn=None, gamma=None):
            ibi = np.diff(np.asarray(t_s, float)) * 1000
            if len(ibi) >= 30:
                a1, a2, q, s2 = eiv(ibi)
                r2 = float(np.clip(a2, -0.995, 0.995))
                r1 = float(np.clip(a1 / (1 - r2), -0.995, 0.995))
                new = torch.tensor([np.arctanh(r1), np.arctanh(r2), np.log(q), np.log(max(s2, 1e-4))], dtype=torch.float32)

                def th_fn(th, net, new=new):
                    return torch.cat([new, th[4:]])
            return super()._run(t_s, th_fn, gamma)

    m = EivFilter.__new__(EivFilter)
    m.__dict__.update(base.__dict__)
    return m


def run_protocol():
    from devmodels import NOISY
    from paper_hyper_ablation import wearable_inputs
    from ppg2ecg.dataset import load_cohort
    from ppg2ecg.pipeline import correct_beat_times
    from ppg2ecg.theory import TheoryFilter
    from structured_posterior import CV

    vit = TheoryFilter.load(CV / "models" / "all_structured_s42.pt")
    W = wearable_inputs()
    rows = []
    for name, m in (("vitaldb map", vit), ("eiv (beta from vitaldb map)", eiv_filter(vit))):
        for rec, v in W.items():
            h = correct_beat_times(m, v["t"], valid=v["valid"], post="clean").hrv()
            rows.append({"model": name, "rec": rec, "act": rec.split("_")[1],
                         **{f"err_{q}": h[q] - v["ref"][q] for q in ("rmssd_ms", "sdnn_ms", "lf_power_ms2", "hf_power_ms2")}})
    d = pd.DataFrame(rows)
    d.to_csv(RES / "protocol_wearable.csv", index=False)
    pd.set_option("display.width", 200)
    t = d.groupby("model")[[c for c in d if c.startswith("err_")]].agg(lambda x: np.nanmedian(np.abs(x)))
    t["rmssd_bias"] = d.groupby("model").err_rmssd_ms.median()
    for a in ("sit", "walk", "run"):
        t[f"rmssd_{a}"] = d[d.act == a].groupby("model").err_rmssd_ms.apply(lambda x: np.nanmedian(np.abs(x)))
    print(t.round(2).to_string())


# ------------------------------------------- label-free recalibration of the map with eiv pseudo-labels
def logit(w):
    w = np.clip(w, 1e-3, 0.99)
    return np.log(w / (1 - w))


def recal_offset(params, w_eiv):
    """Shift delta of log sigma^2 so that the map's median logit jitter fraction equals the eiv median."""
    target = np.median(logit(np.asarray(w_eiv)))
    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        cur = np.median([logit(implied_w(p["a1"], p["a2"], p["q"], p["sigma2"] * np.exp(mid))) for p in params])
        lo, hi = (mid, hi) if cur < target else (lo, mid)
    return (lo + hi) / 2


def run_recal():
    """VitalDB map moved to the wearable recordings. For each held-out subject the offset is estimated from the
    other subjects' recordings without their ECG (eiv pseudo-labels), then the paper protocol is scored."""
    import torch

    from paper_hyper_ablation import wearable_inputs
    from ppg2ecg.pipeline import correct_beat_times
    from ppg2ecg.theory import TheoryFilter
    from structured_posterior import CV, wearable_records
    from train_cnn_on_noisy import noisy_runs_table

    vit = TheoryFilter.load(CV / "models" / "all_structured_s42.pt")
    cal = []
    for rec, v in wearable_records().items():
        try:
            tab = noisy_runs_table([v["seg"]])
        except ValueError:
            continue
        for c, g in tab.groupby("case", sort=False):
            if len(g) >= 200:
                tp = g.ppg_time_s.to_numpy()
                ip = np.diff(tp) * 1000
                cal.append({"subj": rec.split("_")[0], "p": vit.params(tp),
                            "w_eiv": min(6 * eiv(ip)[3] / np.mean(np.diff(ip) ** 2), 0.99)})
    cal = pd.DataFrame(cal)
    W = wearable_inputs()
    rows = []
    for rec, v in W.items():
        subj = rec.split("_")[0]
        oth = cal[cal.subj != subj]
        delta = recal_offset(list(oth.p), oth.w_eiv)

        def th_fn(th, net, delta=delta):
            return torch.cat([th[:3], th[3:4] + delta, th[4:]])

        class Shifted(type(vit)):
            def _run(self, t_s, th_fn_=None, gamma=None, _f=th_fn):
                return super()._run(t_s, _f, gamma)

        m = Shifted.__new__(Shifted)
        m.__dict__.update(vit.__dict__)
        h = correct_beat_times(m, v["t"], valid=v["valid"], post="clean").hrv()
        rows.append({"rec": rec, "act": rec.split("_")[1], "delta": delta,
                     **{f"err_{q}": h[q] - v["ref"][q] for q in ("rmssd_ms", "sdnn_ms", "lf_power_ms2", "hf_power_ms2")}})
    d = pd.DataFrame(rows)
    d.to_csv(RES / "recal_wearable.csv", index=False)
    print("offset delta (log sigma^2): median", round(d.delta.median(), 2), "range", round(d.delta.min(), 2),
          round(d.delta.max(), 2))
    print({c: round(float(np.nanmedian(np.abs(d[c]))), 2) for c in d if c.startswith("err_")},
          "bias", round(float(d.err_rmssd_ms.median()), 2))
    print({a: round(float(np.nanmedian(np.abs(d[d.act == a].err_rmssd_ms))), 2) for a in ("sit", "walk", "run")})


def run_recal_reverse():
    """Wearable map moved to the strict anesthetized windows, recalibrated with eiv pseudo-labels from the strict
    windows of the other patients (no ECG); RMSSD/SDNN of the HRV beat train against the ECG."""
    import torch

    from devmodels import NOISY, STRICT
    from ppg2ecg.dataset import load_cohort
    from ppg2ecg.theory import TheoryFilter
    from sklearn.model_selection import GroupKFold
    from structured_posterior import CV

    wear = TheoryFilter.load(Path(__file__).resolve().parents[1] / "pretrained" / "theory_wearable.pt")
    segs = load_cohort(NOISY)
    fold_of = {}
    for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
        fold_of.update({segs[i].subject: k for i in te})
    fm = {k: TheoryFilter.load(CV / "models" / f"f{k}_structured_s42.pt") for k in range(5)}
    vit = TheoryFilter.load(CV / "models" / "all_structured_s42.pt")
    S = load_cohort(STRICT)
    info = []
    for sg in S:
        tp = np.asarray(sg.ppg_times_s)
        ip = np.diff(tp) * 1000
        info.append({"p": wear.params(tp), "w_eiv": min(6 * eiv(ip)[3] / np.mean(np.diff(ip) ** 2), 0.99)})
    info = pd.DataFrame(info)
    delta_all = recal_offset(list(info.p), info.w_eiv)
    rows = []
    for i, sg in enumerate(S):
        oth = info.drop(index=i)
        delta = delta_all if i % 1 else recal_offset(list(oth.p.iloc[::4]), oth.w_eiv.iloc[::4])

        def th_fn(th, net, delta=delta):
            return torch.cat([th[:3], th[3:4] + delta, th[4:]])

        te, tp = np.asarray(sg.ecg_times_s), np.asarray(sg.ppg_times_s)
        ie = np.diff(te) * 1000
        ref = (np.sqrt(np.mean(np.diff(ie) ** 2)), np.std(ie, ddof=1))
        r = {"unit": sg.name, "delta": delta}
        for lab, m, f in (("vitaldb fold", fm.get(fold_of.get(sg.subject), vit), None), ("wearable map", wear, None),
                          ("wearable map + eiv recal", wear, th_fn)):
            x = m.spectral_ibi(tp, f)                    # the HRV beat train (as the paper's wearable protocol)
            r[f"rmssd_{lab}"] = np.sqrt(np.mean(np.diff(x) ** 2)) - ref[0]
            r[f"sdnn_{lab}"] = np.std(x, ddof=1) - ref[1]
        rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(RES / "recal_strict.csv", index=False)
    print("delta median", round(d.delta.median(), 2))
    for lab in ("vitaldb fold", "wearable map", "wearable map + eiv recal"):
        print(f"{lab:28s} RMSSD mean|e| {np.mean(np.abs(d[f'rmssd_{lab}'])):.2f}  median|e| "
              f"{np.median(np.abs(d[f'rmssd_{lab}'])):.2f}  bias {np.median(d[f'rmssd_{lab}']):+.2f}  "
              f"SDNN mean|e| {np.mean(np.abs(d[f'sdnn_{lab}'])):.2f}")


def shifted(base, delta):
    """``base`` with log sigma^2 shifted by ``delta`` in every window."""
    import torch

    def th_fn(th, net):
        return torch.cat([th[:3], th[3:4] + delta, th[4:]])

    class Shifted(type(base)):
        def _run(self, t_s, th_fn_=None, gamma=None):
            return super()._run(t_s, th_fn, gamma)

    m = Shifted.__new__(Shifted)
    m.__dict__.update(base.__dict__)
    return m


def run_recal_curve(reps=200, grid=np.round(np.arange(-5.0, 0.51, 0.1), 2)):
    """How many unlabelled target recordings the offset needs: for each held-out subject, n random beat runs
    (>= 200 beats) of the other subjects give the offset; the paper protocol error is read off a precomputed
    error-vs-offset grid of each recording."""
    from paper_hyper_ablation import wearable_inputs
    from ppg2ecg.pipeline import correct_beat_times
    from ppg2ecg.theory import TheoryFilter
    from structured_posterior import CV, wearable_records
    from train_cnn_on_noisy import noisy_runs_table

    vit = TheoryFilter.load(CV / "models" / "all_structured_s42.pt")
    cal = []
    for rec, v in wearable_records().items():
        try:
            tab = noisy_runs_table([v["seg"]])
        except ValueError:
            continue
        for c, g in tab.groupby("case", sort=False):
            if len(g) >= 200:
                tp = g.ppg_time_s.to_numpy()
                ip = np.diff(tp) * 1000
                cal.append({"subj": rec.split("_")[0], "p": vit.params(tp),
                            "w_eiv": min(6 * eiv(ip)[3] / np.mean(np.diff(ip) ** 2), 0.99)})
    cal = pd.DataFrame(cal)
    W = wearable_inputs()
    E = {}
    for rec, v in W.items():
        E[rec] = np.array([correct_beat_times(shifted(vit, float(dl)), v["t"], valid=v["valid"], post="clean").hrv()
                           ["rmssd_ms"] - v["ref"]["rmssd_ms"] for dl in grid])
    pd.DataFrame(E, index=grid).to_csv(RES / "recal_grid.csv")
    rng = np.random.default_rng(0)
    out = []
    for n in (1, 2, 3, 5, 10, 20, 40):
        meds, dls = [], []
        for _ in range(reps):
            errs = []
            for rec in W:
                oth = cal[cal.subj != rec.split("_")[0]]
                pick = oth.iloc[rng.choice(len(oth), size=min(n, len(oth)), replace=False)]
                dl = recal_offset(list(pick.p), pick.w_eiv)
                dls.append(dl)
                errs.append(abs(np.interp(dl, grid, E[rec])))
            meds.append(np.nanmedian(errs))
        out.append({"n_runs": n, "rmssd_mae_median": np.median(meds), "p10": np.percentile(meds, 10),
                    "p90": np.percentile(meds, 90), "delta_sd": np.std(dls)})
    o = pd.DataFrame(out)
    best = np.nanmedian(np.abs(pd.DataFrame(E, index=grid)), axis=1)
    o.to_csv(RES / "recal_curve.csv", index=False)
    print(o.round(2).to_string(index=False))
    print("best fixed offset", grid[np.argmin(best)], "error", round(best.min(), 2), "| no offset",
          round(best[np.argmin(np.abs(grid))], 2))


def run_recal_scalefree():
    """The scale-free map (paper_stat_ablation 'scalefree') with and without the eiv recalibration, both directions:
    trained on all of VitalDB -> wearable (paper protocol), trained on all wearable recordings -> strict windows
    (HRV beat train). Offsets from the other subjects / patients without their ECG."""
    from devmodels import NOISY, STRICT
    from paper_hyper_ablation import wearable_inputs
    from paper_stat_ablation import model
    from ppg2ecg.dataset import load_cohort
    from ppg2ecg.pipeline import correct_beat_times
    from structured_posterior import wearable_records
    from train_cnn_on_noisy import noisy_runs_table

    W = wearable_inputs()
    m_v = model("scalefree").fit(noisy_runs_table(load_cohort(NOISY)))
    m_w = model("scalefree").fit(noisy_runs_table([v["seg"] for v in W.values()]))
    # forward
    cal = []
    for rec, v in wearable_records().items():
        try:
            tab = noisy_runs_table([v["seg"]])
        except ValueError:
            continue
        for c, g in tab.groupby("case", sort=False):
            if len(g) >= 200:
                tp = g.ppg_time_s.to_numpy()
                ip = np.diff(tp) * 1000
                cal.append({"subj": rec.split("_")[0], "p": m_v.params(tp),
                            "w_eiv": min(6 * eiv(ip)[3] / np.mean(np.diff(ip) ** 2), 0.99)})
    cal = pd.DataFrame(cal)
    rows = []
    for rec, v in W.items():
        oth = cal[cal.subj != rec.split("_")[0]]
        dl = recal_offset(list(oth.p), oth.w_eiv)
        for lab, m in (("scalefree", m_v), ("scalefree + recal", shifted(m_v, dl))):
            h = correct_beat_times(m, v["t"], valid=v["valid"], post="clean").hrv()
            rows.append({"model": lab, "rec": rec, "act": rec.split("_")[1], "delta": dl,
                         **{f"err_{q}": h[q] - v["ref"][q] for q in ("rmssd_ms", "sdnn_ms", "lf_power_ms2",
                                                                      "hf_power_ms2")}})
    d = pd.DataFrame(rows)
    d.to_csv(RES / "recal_scalefree_wearable.csv", index=False)
    pd.set_option("display.width", 200)
    t = d.groupby("model")[[c for c in d if c.startswith("err_")]].agg(lambda x: np.nanmedian(np.abs(x)))
    t["rmssd_bias"] = d.groupby("model").err_rmssd_ms.median()
    t["delta"] = d.groupby("model").delta.median()
    for a_ in ("sit", "walk", "run"):
        t[f"rmssd_{a_}"] = d[d.act == a_].groupby("model").err_rmssd_ms.apply(lambda x: np.nanmedian(np.abs(x)))
    print("VitalDB-trained scale-free map -> wearable (paper protocol)")
    print(t.round(2).to_string())
    # reverse
    S = load_cohort(STRICT)
    info = []
    for sg in S:
        tp = np.asarray(sg.ppg_times_s)
        ip = np.diff(tp) * 1000
        info.append({"p": m_w.params(tp), "w_eiv": min(6 * eiv(ip)[3] / np.mean(np.diff(ip) ** 2), 0.99)})
    info = pd.DataFrame(info)
    rows = []
    for i, sg in enumerate(S):
        oth = info.drop(index=i)
        dl = recal_offset(list(oth.p.iloc[::4]), oth.w_eiv.iloc[::4])
        te, tp = np.asarray(sg.ecg_times_s), np.asarray(sg.ppg_times_s)
        ie = np.diff(te) * 1000
        r = {"unit": sg.name, "delta": dl}
        for lab, m in (("scalefree", m_w), ("scalefree + recal", shifted(m_w, dl))):
            x = m.spectral_ibi(tp)
            r[f"rmssd_{lab}"] = np.sqrt(np.mean(np.diff(x) ** 2)) - np.sqrt(np.mean(np.diff(ie) ** 2))
            r[f"sdnn_{lab}"] = np.std(x, ddof=1) - np.std(ie, ddof=1)
        rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(RES / "recal_scalefree_strict.csv", index=False)
    print()
    print("Wearable-trained scale-free map -> strict anesthetized (HRV beat train); delta median",
          round(d.delta.median(), 2))
    for lab in ("scalefree", "scalefree + recal"):
        print(f"{lab:20s} RMSSD mean|e| {np.mean(np.abs(d[f'rmssd_{lab}'])):.2f}  median|e| "
              f"{np.median(np.abs(d[f'rmssd_{lab}'])):.2f}  bias {np.median(d[f'rmssd_{lab}']):+.2f}  "
              f"SDNN mean|e| {np.mean(np.abs(d[f'sdnn_{lab}'])):.2f}")


# ------------------------------------------- auto-adaptation on the recording itself (PPG only, causal)
def nan_acov_sums(x, lags=L):
    """Sums of lagged products and pair counts of one interval run (NaN = excluded interval)."""
    x = np.asarray(x, float)
    x = x - np.nanmean(x)
    S, N = np.zeros(lags + 1), np.zeros(lags + 1)
    for k in range(lags + 1):
        p = x[: len(x) - k] * x[k:]
        ok = np.isfinite(p)
        S[k], N[k] = p[ok].sum(), ok.sum()
    return S, N


def map_logit(m, t):
    p = m.params(t)
    return float(logit(implied_w(p["a1"], p["a2"], p["q"], p["sigma2"])))


def self_delta(m, runs, min_iv=60):
    """Offset of log sigma^2 from PPG beat-time runs alone: pooled autocovariance -> eiv jitter fraction w_hat;
    logit of the map's implied w is linear in the offset, so delta = logit(w_hat) - median map logit.
    None if fewer than ``min_iv`` usable intervals."""
    from ppg2ecg.ibi import clean_ibi_nan

    S, N, d2, nd, lg = np.zeros(L + 1), np.zeros(L + 1), 0.0, 0, []
    for t in runs:
        if len(t) < 30:
            continue
        x = clean_ibi_nan(np.diff(t) * 1000.0)[0]
        s_, n_ = nan_acov_sums(x)
        S, N = S + s_, N + n_
        d = np.diff(x)
        d = d[np.isfinite(d)]
        d2, nd = d2 + float(np.sum(d ** 2)), nd + len(d)
        lg.append(map_logit(m, t))
    if nd < min_iv or not lg:
        return None
    s2 = eiv_g(S / np.maximum(N, 1))[3]
    w_hat = min(6 * s2 / (d2 / nd), 0.99)
    return float(logit(w_hat) - np.median(lg))


def run_selfadapt(block_s=30.0):
    """VitalDB map auto-adapted on each wearable recording from that recording's own PPG beat times:
    'self, whole recording' (delta from all of it), 'self, online' (delta of each 30-s block from the beats up to
    the block's end; filter on the 300-s window), 'self, causal' (same delta; the filter sees only beats up to the
    block's end), and 'population' (delta from the other subjects' recordings, PPG only). Table-4 (wearable) pipeline."""
    from ppg2ecg.ibi import clean_ibi
    from structured_posterior import CV, StructuredV2, ecg_ref, pieces, pooled, wearable_records

    vit = StructuredV2.load(CV / "models" / "all_structured_s42.pt")
    W = wearable_records()
    T = {rec: v["t"]["pleth2"] for rec, v in W.items()}
    P = {rec: [t[ii] for ii in pieces(t)] for rec, t in T.items()}
    # per recording: eiv logit and median map logit (for the population offsets)
    per = {}
    for rec, runs in P.items():
        dl = self_delta(vit, runs)
        per[rec] = dl
    rows, trace = [], []
    for rec, v in W.items():
        if not P[rec]:
            continue
        t, ref = T[rec], ecg_ref(v)
        subj = rec.split("_")[0]
        pop = float(np.median([d for r, d in per.items() if r.split("_")[0] != subj and d is not None]))
        whole = per[rec] if per[rec] is not None else 0.0
        out = {}
        for lab, dl in (("vitaldb map", 0.0), ("population", pop), ("self, whole recording", whole)):
            m = shifted(vit, dl)
            out[lab] = pooled([clean_ibi(m.spectral_ibi(x)) for x in P[rec]])
        # online: block ends on a common clock from the first beat
        t0 = t[0]
        ends = np.arange(t0 + block_s, t[-1] + block_s, block_s)
        dk = []
        for e in ends:
            d = self_delta(vit, [x[x <= e] for x in P[rec]])
            dk.append(0.0 if d is None else d)
            trace.append({"rec": rec, "t_s": e - t0, "delta": dk[-1], "whole": whole})
        on, ca = [], []
        for x in P[rec]:
            iv_on = np.full(len(x) - 1, np.nan)
            iv_ca = np.full(len(x) - 1, np.nan)
            blk = np.clip(np.searchsorted(ends, x[1:], side="left"), 0, len(ends) - 1)   # block of each interval
            for b in np.unique(blk):
                sel = blk == b
                m = shifted(vit, dk[b])
                iv_on[sel] = m.spectral_ibi(x)[sel]
                past = x[x <= ends[b]]
                if len(past) >= 30:
                    iv_ca[sel] = m.spectral_ibi(past)[sel[: len(past) - 1]]
            on.append(clean_ibi(iv_on))
            ca.append(clean_ibi(iv_ca) if np.isfinite(iv_ca).sum() > 10 else iv_ca)
        out["self, online"] = pooled(on)
        out["self, causal"] = pooled(ca)
        for lab, h in out.items():
            rows.append({"record": rec, "activity": rec.split("_")[1], "setting": lab,
                         "err_rmssd_ms": h["rmssd_ms"] - ref["rmssd_ms"], "err_sdnn_ms": h["sdnn_ms"] - ref["sdnn_ms"],
                         "delta": {"vitaldb map": 0.0, "population": pop, "self, whole recording": whole}.get(lab, np.nan)})
    d = pd.DataFrame(rows)
    d.to_csv(RES / "selfadapt_wearable.csv", index=False)
    pd.DataFrame(trace).to_csv(RES / "selfadapt_trace.csv", index=False)
    d["abs"] = d.err_rmssd_ms.abs()
    pd.set_option("display.width", 200)
    print(d.pivot_table(index="setting", columns="activity", values="abs", aggfunc="median").round(2).to_string())
    print(d.pivot_table(index="setting", columns="activity", values="err_rmssd_ms", aggfunc="median").round(2).to_string())
    print(d.groupby("setting")["abs"].median().round(2).to_string())
    print(d.groupby("setting").err_sdnn_ms.apply(lambda x: x.abs().median()).round(2).to_string())
    tr = pd.DataFrame(trace)
    tr["err"] = (tr.delta - tr.whole).abs()
    print(tr.groupby(tr.t_s.round()).agg(med_abs_dev=("err", "median"), n=("rec", "size")).round(2).head(17).to_string())


def run_autoadapt(reps=200, min_beats=100):
    """Auto-adaptation from PPG alone (no ECG anywhere, not even to cut runs): pieces of validity-gated PPG beats;
    per piece the eiv jitter logit and the map's implied logit. Offset for a held-out subject = median eiv logit -
    median map logit over the other subjects' pieces (or over the recording's own pieces: 'self'). Errors from a
    delta grid for the Table-4 (wearable) pipeline (selfadapt_grid.csv, from run_selfadapt_grid) and the gated protocol."""
    from paper_hyper_ablation import wearable_inputs
    from ppg2ecg.ibi import clean_ibi_nan
    from ppg2ecg.pipeline import correct_beat_times, split_runs, window_ids
    from structured_posterior import CV, StructuredV2

    vit = StructuredV2.load(CV / "models" / "all_structured_s42.pt")
    W = wearable_inputs()
    pcs = []
    for rec, v in W.items():
        t = np.asarray(v["t"], float)
        run = split_runs(t, valid=v["valid"])
        for r in np.unique(run[run >= 0]):
            idx = np.flatnonzero(run == r)
            wid = window_ids(t[idx])
            for w in np.unique(wid):
                tt = t[idx[wid == w]]
                if len(tt) < min_beats:
                    continue
                x = clean_ibi_nan(np.diff(tt) * 1000.0)[0]
                S, N = nan_acov_sums(x)
                d = np.diff(x)
                d = d[np.isfinite(d)]
                s2 = eiv_g(S / np.maximum(N, 1))[3]
                pcs.append({"rec": rec, "subj": rec.split("_")[0], "lw": float(logit(min(6 * s2 / np.mean(d ** 2), 0.99))),
                            "lm": map_logit(vit, tt)})
    pcs = pd.DataFrame(pcs)
    pcs.to_csv(RES / "autoadapt_pieces.csv", index=False)
    G = np.arange(-10, 1.01, 0.25)
    grid = []
    for rec, v in W.items():
        for g in G:
            h = correct_beat_times(shifted(vit, float(g)), v["t"], valid=v["valid"], post="clean").hrv()
            grid.append({"rec": rec, "delta": g, "err": h["rmssd_ms"] - v["ref"]["rmssd_ms"],
                         "err_sdnn": h["sdnn_ms"] - v["ref"]["sdnn_ms"], "err_hf": h["hf_power_ms2"] - v["ref"]["hf_power_ms2"]})
    gated = pd.DataFrame(grid)
    gated.to_csv(RES / "autoadapt_grid_gated.csv", index=False)
    table = pd.read_csv(RES / "selfadapt_grid.csv")
    rng = np.random.default_rng(0)

    def delta_of(p):
        return float(np.median(p.lw) - np.median(p.lm)) if len(p) else 0.0

    def at(gr, rec, dl, col="err"):
        x = gr[gr.rec == rec]
        return float(np.interp(np.clip(dl, G[0], G[-1]), x.delta, x[col])) if len(x) else np.nan

    rows = []
    for rec in W:
        subj = rec.split("_")[0]
        oth = pcs[pcs.subj != subj]
        ds = {"none": 0.0, "population": delta_of(oth), "self": delta_of(pcs[pcs.rec == rec])}
        for lab, dl in ds.items():
            rows.append({"rec": rec, "act": rec.split("_")[1], "setting": lab, "delta": dl,
                         "table": at(table, rec, dl), "gated": at(gated, rec, dl),
                         "gated_sdnn": at(gated, rec, dl, "err_sdnn"), "gated_hf": at(gated, rec, dl, "err_hf")})
        recs_o = list(oth.rec.unique())
        for n in (1, 3, 10, 40):
            for k in range(reps):
                pick = rng.choice(recs_o, size=min(n, len(recs_o)), replace=False)
                dl = delta_of(oth[oth.rec.isin(pick)])
                rows.append({"rec": rec, "act": rec.split("_")[1], "setting": f"n={n}", "rep": k, "delta": dl,
                             "table": at(table, rec, dl), "gated": at(gated, rec, dl)})
    d = pd.DataFrame(rows)
    d.to_csv(RES / "autoadapt_wearable.csv", index=False)
    pd.set_option("display.width", 200)
    main = d[~d.setting.str.startswith("n=")]
    for col in ("table", "gated"):
        print(f"\n== {col} pipeline: median |RMSSD error| (ms)")
        t = main.assign(a=main[col].abs()).pivot_table(index="setting", columns="act", values="a", aggfunc="median")
        t["all"] = main.assign(a=main[col].abs()).groupby("setting").a.median()
        t["bias_sit"] = main[main.act == "sit"].groupby("setting")[col].median()
        print(t.round(2).to_string())
    print("\ngated SDNN / HF:", main.groupby("setting").apply(
        lambda x: (round(x.gated_sdnn.abs().median(), 2), round(x.gated_hf.abs().median(), 1))).to_string())
    print("population delta: median %.2f range %.2f..%.2f" % (main[main.setting == "population"].delta.median(),
          main[main.setting == "population"].delta.min(), main[main.setting == "population"].delta.max()))
    cv = d[d.setting.str.startswith("n=")]
    for col in ("table", "gated"):
        per = cv.assign(a=cv[col].abs()).groupby(["setting", "rep"]).a.median()
        print(col, "convergence:", per.groupby("setting").agg(["median", lambda x: x.quantile(.1), lambda x: x.quantile(.9)])
              .round(2).to_string())


def piece_logits(vit, tt):
    """(eiv jitter logit, map logit) of one piece of PPG beat times, or None if too short."""
    from ppg2ecg.ibi import clean_ibi_nan

    if len(tt) < 30:
        return None
    x = clean_ibi_nan(np.diff(tt) * 1000.0)[0]
    d = np.diff(x)
    d = d[np.isfinite(d)]
    if len(d) < 20:
        return None
    S, N = nan_acov_sums(x)
    s2 = eiv_g(S / np.maximum(N, 1))[3]
    return float(logit(min(6 * s2 / np.mean(d ** 2), 0.99))), map_logit(vit, tt)


def run_autoadapt_online(block_s=30.0, tau_s=480.0):
    """Causal auto-adaptation: the offset starts at the population value (other subjects' unlabelled, gated PPG)
    and moves toward the recording's own estimate (gated PPG up to now) with weight k = T/(T + tau_s), T the
    duration of accepted PPG so far; updated every block_s. 'online': filter on the 300-s window with the current
    offset; 'causal': the filter also sees only beats up to the block's end. Table-4 (wearable) pipeline."""
    from paper_hyper_ablation import wearable_inputs
    from ppg2ecg.ibi import clean_ibi
    from ppg2ecg.pipeline import split_runs, window_ids
    from structured_posterior import CV, StructuredV2, ecg_ref, pieces, pooled, wearable_records

    vit = StructuredV2.load(CV / "models" / "all_structured_s42.pt")
    pcs = pd.read_csv(RES / "autoadapt_pieces.csv")
    Wg, Wt = wearable_inputs(), wearable_records()
    rows, trace = [], []
    for rec, v in Wt.items():
        t = v["t"]["pleth2"]
        P = [t[ii] for ii in pieces(t)]
        if not P or rec not in Wg:
            continue
        ref = ecg_ref(v)
        pop = float(np.median(pcs[pcs.subj != rec.split("_")[0]].lw) - np.median(pcs[pcs.subj != rec.split("_")[0]].lm))
        tg = np.asarray(Wg[rec]["t"], float)
        run = split_runs(tg, valid=Wg[rec]["valid"])
        G = []
        for r in np.unique(run[run >= 0]):
            idx = np.flatnonzero(run == r)
            wid = window_ids(tg[idx])
            G += [tg[idx[wid == w]] for w in np.unique(wid)]
        t0 = t[0]
        ends = np.arange(t0 + block_s, t[-1] + block_s, block_s)
        dk = []
        for e in ends:
            seg = [g[g <= e] for g in G]
            lg = [piece_logits(vit, s) for s in seg]
            lg = [x for x in lg if x is not None]
            T = float(sum(s[-1] - s[0] for s in seg if len(s) >= 30))
            if lg:
                own = float(np.median([a for a, _ in lg]) - np.median([b for _, b in lg]))
                k = T / (T + tau_s)
                dk.append(pop + k * (own - pop))
            else:
                own, k = np.nan, 0.0
                dk.append(pop)
            trace.append({"rec": rec, "t_s": e - t0, "T_s": T, "k": k, "own": own, "delta": dk[-1], "pop": pop})
        out = {"population": pooled([clean_ibi(shifted(vit, pop).spectral_ibi(x)) for x in P])}
        on, ca = [], []
        for x in P:
            iv_on, iv_ca = np.full(len(x) - 1, np.nan), np.full(len(x) - 1, np.nan)
            blk = np.clip(np.searchsorted(ends, x[1:], side="left"), 0, len(ends) - 1)
            for b in np.unique(blk):
                sel = blk == b
                m = shifted(vit, dk[b])
                iv_on[sel] = m.spectral_ibi(x)[sel]
                past = x[x <= ends[b]]
                if len(past) >= 30:
                    iv_ca[sel] = m.spectral_ibi(past)[sel[: len(past) - 1]]
            on.append(clean_ibi(iv_on))
            ca.append(clean_ibi(iv_ca))
        out["auto, online"] = pooled(on)
        out["auto, causal"] = pooled(ca)
        out["auto, final offset"] = pooled([clean_ibi(shifted(vit, dk[-1]).spectral_ibi(x)) for x in P])
        for lab, h in out.items():
            rows.append({"record": rec, "activity": rec.split("_")[1], "setting": lab,
                         "err_rmssd_ms": h["rmssd_ms"] - ref["rmssd_ms"], "err_sdnn_ms": h["sdnn_ms"] - ref["sdnn_ms"]})
    d = pd.DataFrame(rows)
    d.to_csv(RES / "autoadapt_online.csv", index=False)
    pd.DataFrame(trace).to_csv(RES / "autoadapt_online_trace.csv", index=False)
    d["abs"] = d.err_rmssd_ms.abs()
    t = d.pivot_table(index="setting", columns="activity", values="abs", aggfunc="median")
    t["all"] = d.groupby("setting")["abs"].median()
    t["bias_sit"] = d[d.activity == "sit"].groupby("setting").err_rmssd_ms.median()
    t["sdnn"] = d.groupby("setting").err_sdnn_ms.apply(lambda x: x.abs().median())
    print(t.round(2).to_string())
    tr = pd.DataFrame(trace)
    print(tr.groupby(tr.t_s.round()).agg(k=("k", "median"), T=("T_s", "median")).round(2).iloc[::2].to_string())


def run_selfadapt_grid():
    """Table-4 (wearable) pipeline errors of every wearable recording over a grid of offsets (for run_autoadapt)."""
    from ppg2ecg.ibi import clean_ibi
    from structured_posterior import CV, StructuredV2, ecg_ref, pieces, pooled, wearable_records

    vit = StructuredV2.load(CV / "models" / "all_structured_s42.pt")
    rows = []
    for rec, v in wearable_records().items():
        t = v["t"]["pleth2"]
        P = [t[ii] for ii in pieces(t)]
        if not P:
            continue
        ref = ecg_ref(v)
        for g in np.arange(-10, 1.01, 0.25):
            h = pooled([clean_ibi(shifted(vit, float(g)).spectral_ibi(x)) for x in P])
            rows.append({"rec": rec, "delta": g, "err": h["rmssd_ms"] - ref["rmssd_ms"]})
    pd.DataFrame(rows).to_csv(RES / "selfadapt_grid.csv", index=False)


def run_selfadapt_reverse():
    """Wearable map auto-adapted on each strict anesthetized window from that window's own PPG beat times."""
    from devmodels import STRICT
    from ppg2ecg.dataset import load_cohort
    from ppg2ecg.theory import TheoryFilter

    wear = TheoryFilter.load(Path(__file__).resolve().parents[1] / "pretrained" / "theory_wearable.pt")
    rows = []
    for sg in load_cohort(STRICT):
        te, tp = np.asarray(sg.ecg_times_s), np.asarray(sg.ppg_times_s)
        ie = np.diff(te) * 1000
        ref = (np.sqrt(np.mean(np.diff(ie) ** 2)), np.std(ie, ddof=1))
        dl = self_delta(wear, [tp])
        r = {"unit": sg.name, "delta": dl}
        for lab, m in (("wearable map", wear), ("wearable map, self-adapted", shifted(wear, 0.0 if dl is None else dl))):
            x = m.spectral_ibi(tp)
            r[f"rmssd_{lab}"] = np.sqrt(np.mean(np.diff(x) ** 2)) - ref[0]
            r[f"sdnn_{lab}"] = np.std(x, ddof=1) - ref[1]
        rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(RES / "selfadapt_strict.csv", index=False)
    for c in [c for c in d if c.startswith("rmssd_")]:
        print(f"{c:40s} median|e| {d[c].abs().median():.2f} mean|e| {d[c].abs().mean():.2f} bias {d[c].median():+.2f}")
    print("delta median", round(d.delta.median(), 2))


def run_selfadapt_halves():
    """Sampling noise of the own (per-recording) offset: self_delta on the first and second half of each wearable
    recording; (a - b)^2 / 4 estimates the sampling variance of the whole-recording offset."""
    from structured_posterior import CV, StructuredV2, pieces, wearable_records

    vit = StructuredV2.load(CV / "models" / "all_structured_s42.pt")
    rows = []
    for rec, v in wearable_records().items():
        t = v["t"]["pleth2"]
        P = [t[ii] for ii in pieces(t)]
        if not P:
            continue
        mid = (t[0] + t[-1]) / 2
        rows.append({"rec": rec, "act": rec.split("_")[1], "whole": self_delta(vit, P),
                     "a": self_delta(vit, [x[x <= mid] for x in P]), "b": self_delta(vit, [x[x > mid] for x in P])})
    d = pd.DataFrame(rows)
    d.to_csv(RES / "selfadapt_halves.csv", index=False)
    # error of the own offset against the offset that zeroes each recording's RMSSD error (selfadapt_grid)
    g = pd.read_csv(RES / "selfadapt_grid.csv")

    def zero(x):
        x = x.sort_values("delta")
        e, dl = x.err.to_numpy(), x.delta.to_numpy()
        i = np.flatnonzero(np.sign(e[:-1]) != np.sign(e[1:]))
        return np.nan if not len(i) else dl[i[0]] - e[i[0]] * (dl[i[0] + 1] - dl[i[0]]) / (e[i[0] + 1] - e[i[0]])

    j = d.set_index("rec").join(pd.Series({r: zero(x) for r, x in g.groupby("rec")}, name="true")).dropna()
    rsd = lambda x: 1.4826 * float(np.median(np.abs(x - np.median(x))))
    err, smp = rsd(j.whole - j.true), rsd((j.a - j.b) / 2)
    print(f"n={len(j)}: own-offset error median {(j.whole - j.true).median():.2f}, robust SD {err:.2f} = sampling "
          f"{smp:.2f} (+) persistent {np.sqrt(max(err ** 2 - smp ** 2, 0)):.2f}; true offsets robust SD {rsd(j.true):.2f}; "
          f"variance-ratio weight {rsd(j.true) ** 2 / (rsd(j.true) ** 2 + err ** 2):.2f}")


def run_recal_table():
    """Former Table-5 row (superseded by run_autoadapt_online, Table 4): the VitalDB map with the label-free offsets of run_recal (one per held-out subject, from the
    other subjects' unlabelled runs), scored with the pipeline of the table (structured_posterior.wearable_rows)."""
    from structured_posterior import CV, StructuredV2, wearable_records, wearable_rows

    vit = StructuredV2.load(CV / "models" / "all_structured_s42.pt")
    delta = pd.read_csv(RES / "recal_wearable.csv").set_index("rec").delta
    rows = []
    for rec, v in wearable_records().items():
        rows += [r for r in wearable_rows(rec, v, "vitaldb_recal", shifted(vit, float(delta[rec])))
                 if r["hrv_from"] == "posterior"]
    d = pd.DataFrame(rows)
    d.to_csv(RES / "recal_table_wearable.csv", index=False)
    print(d.groupby("activity").agg(abs=("abs_err_rmssd_ms", "median"), signed=("err_rmssd_ms", "median"),
                                    sdnn=("abs_err_sdnn_ms", "median"), n=("record", "size")).round(2).to_string())
    print("all", round(d.abs_err_rmssd_ms.median(), 2))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selfadapt":
        RES.mkdir(parents=True, exist_ok=True)
        run_selfadapt()
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "autoadapt":
        RES.mkdir(parents=True, exist_ok=True)
        if not (RES / "selfadapt_grid.csv").exists():
            run_selfadapt_grid()
        run_autoadapt()
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "autoadapt_online":
        RES.mkdir(parents=True, exist_ok=True)
        run_autoadapt_online()
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "selfadapt_halves":
        RES.mkdir(parents=True, exist_ok=True)
        run_selfadapt_halves()
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "selfadapt_reverse":
        RES.mkdir(parents=True, exist_ok=True)
        run_selfadapt_reverse()
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "recal_table":
        RES.mkdir(parents=True, exist_ok=True)
        run_recal_table()
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "recal_scalefree":
        RES.mkdir(parents=True, exist_ok=True)
        run_recal_scalefree()
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "recal_curve":
        RES.mkdir(parents=True, exist_ok=True)
        run_recal_curve()
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "recal_reverse":
        RES.mkdir(parents=True, exist_ok=True)
        run_recal_reverse()
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "recal":
        RES.mkdir(parents=True, exist_ok=True)
        run_recal()
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "protocol":
        RES.mkdir(parents=True, exist_ok=True)
        run_protocol()
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "trains":
        RES.mkdir(parents=True, exist_ok=True)
        run_trains()
        sys.exit()
    which = sys.argv[1] if len(sys.argv) > 1 else "vitaldb"
    RES.mkdir(parents=True, exist_ok=True)
    if which in ("vitaldb", "wearable"):
        d = run_vitaldb() if which == "vitaldb" else run_wearable()
        d.to_pickle(RES / f"{which}.pkl")
    report()
