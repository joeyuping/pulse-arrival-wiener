#!/usr/bin/env python3
"""Theory filter (StructuredV2, slow_mmse_post): posterior HRV everywhere, combined training, channel-noise plug-in.

The theory filter's corrected beat times are the MMSE estimate (gamma = 1), so HRV computed from them is biased low
by construction; its HRV output is the posterior expectation (smoothed estimate + the variance the smoother
removed; structured_v2.posterior_parts). Per contiguous PPG run (split_runs, >= 30 beats, ~300 s windows) and
pooled over runs: RMSSD^2 = sum(diff^2 + add_d) / n_diff, SDNN^2 = var(IBI) + mean(add_v). Corrected IBIs are
artifact-cleaned (clean_ibi) before pooling ("post_clean"); "post_raw" skips the cleaning.

Parts (env SP_PARTS, default "cv,wearable,gate"):
    cv        less strict VitalDB cohort, patient 5-fold CV (fold models of vitaldb_cv.py; seeds SP_SEEDS);
              same intervals and ECG-artifact masking as external_reasonable80.evaluate; paired against the
              adaptive linear (calibrated) model from vitaldb_cv/by_window.csv
    wearable  wearable dataset, leave-one-subject-out, end to end (pleth_2): theory filter trained on the other
              21 adults ("wearable"), on the less strict VitalDB cohort + the other adults ("vitaldb+wearable"),
              and the whole-cohort VitalDB model ("vitaldb"); HRV from beat times and from the posterior
    gate      channel-noise plug-in: the jitter variance sigma^2 of the theory filter is set from the measured
              disagreement between the six PPG channels, sigma^2 = kappa x disagreement ("sigma"), and in addition
              the true-IBI spectrum level q is moment-matched so that MSSD_E = MSSD_PPG - 6 sigma^2 ("moment");
              kappa fitted leave-one-subject-out; input pleth_2 or the six-channel average ("fused6")

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper python benchmarks/structured_posterior.py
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
from external_reasonable80 import evaluate
from mixed_training import make
from ppg2ecg.dataset import load_cohort
from ppg2ecg.ibi import clean_ibi, clean_ibi_nan
from ppg2ecg.pipeline import MIN_RUN, WINDOW_S, split_runs
from structured_v2 import StructuredV2
from train_cnn_on_noisy import noisy_runs_table

OUT = RESULTS / "structured_posterior"
CV = RESULTS / "vitaldb_cv"
PARTS = os.environ.get("SP_PARTS", "cv,wearable,gate")
SEEDS = tuple(int(s) for s in os.environ.get("SP_SEEDS", "42,1,2").split(","))
JOBS = int(os.environ.get("SP_JOBS", os.environ.get("PPG2ECG_JOBS", str(os.cpu_count()))))
CHS = ["pleth_1", "pleth_2", "pleth_3", "pleth_4", "pleth_5", "pleth_6"]
KAPPA = np.round(np.arange(0, float(os.environ.get("SP_KMAX", "4")) + 1e-9, float(os.environ.get("SP_KSTEP", "0.25"))), 2)
NOISE = os.environ.get("SP_NOISE", "disagree")      # "disagree" (mean squared offset) or "robust" (see below)
SUFFIX = "" if NOISE == "disagree" else f"_{NOISE}"


# ---------------------------------------------------------------- posterior HRV, gap-aware
def pieces(t):
    """Beat-index arrays: contiguous PPG runs, cut into ~300 s windows (as predict_deviation_windowed)."""
    run = split_runs(t, MIN_RUN)
    out = []
    for r in np.unique(run[run >= 0]):
        idx = np.flatnonzero(run == r)
        tr = t[idx]
        n_win = max(1, int(round((tr[-1] - tr[0]) / WINDOW_S)))
        edges = np.linspace(tr[0], tr[-1], n_win + 1)
        wid = np.clip(np.searchsorted(edges, tr, side="right") - 1, 0, n_win - 1)
        out += [idx[wid == w] for w in range(n_win) if np.sum(wid == w) >= 10]
    return out


def pooled(ibis, add_d=None, add_v=None):
    """HRV over pieces (NaN = excluded interval); posterior additions weighted by each piece's counts."""
    add_d = add_d or [0.0] * len(ibis)
    add_v = add_v or [0.0] * len(ibis)
    v_all, d_all, sd, sv = [], [], 0.0, 0.0
    for x, ad, av in zip(ibis, add_d, add_v):
        v = x[np.isfinite(x)]
        d = np.diff(x)
        d = d[np.isfinite(d)]
        v_all.append(v)
        d_all.append(d)
        sd += len(d) * ad
        sv += len(v) * av
    v, d = np.concatenate(v_all), np.concatenate(d_all)
    if len(v) < 30 or len(d) < 20:
        return {"rmssd_ms": np.nan, "sdnn_ms": np.nan, "mean_hr_bpm": np.nan}
    return {"rmssd_ms": float(np.sqrt((np.sum(d**2) + sd) / len(d))),
            "sdnn_ms": float(np.sqrt(np.var(v, ddof=1) + sv / len(v))),
            "mean_hr_bpm": float(np.mean(60000.0 / v))}


def posterior(model, t, mask=None, th_fn_for=None, clean=True):
    """The theory filter's HRV of the PPG beat times t (s): for a model trained with the spectral loss (the
    library default) RMSSD / SDNN of its G^(1/2) beat train, otherwise the posterior formula.
    mask(piece_idx) -> bool array of intervals to drop. th_fn_for(piece_ppg_ibi_ms) -> th_fn for the parameter
    override (gate)."""
    spectral = getattr(model, "loss", "posterior") == "spectral"
    ibis, ad, av = [], [], []
    for ii in pieces(t):
        th_fn = th_fn_for(np.diff(t[ii]) * 1000) if th_fn_for else None
        if spectral:
            cor, a_d, a_v = model.spectral_ibi(t[ii], th_fn), 0.0, 0.0
        else:
            cor, a_d, a_v = model.posterior_parts(t[ii], th_fn)
        if clean:
            cor = clean_ibi(cor)
        if mask is not None:
            cor = cor.copy()
            cor[mask(ii)] = np.nan
        ibis.append(cor)
        ad.append(a_d)
        av.append(a_v)
    return pooled(ibis, ad, av) if ibis else {"rmssd_ms": np.nan, "sdnn_ms": np.nan, "mean_hr_bpm": np.nan}


# ---------------------------------------------------------------- part cv
def fit_save(path, kind, seed, table_fn):
    if path.exists():
        return StructuredV2.load(path)
    m = make(kind, seed).fit(table_fn())
    m.save(path)
    return m


def part_cv():
    segs = load_cohort(NOISY)
    folds = np.zeros(len(segs), int)
    for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
        folds[te] = k
    torch.set_num_threads(4)
    jobs = [(k, s) for k in range(5) for s in SEEDS
            if not (CV / "models" / f"f{k}_structured_s{s}.pt").exists()]
    if jobs:
        print(f"  training {len(jobs)} fold models", flush=True)
        Parallel(n_jobs=JOBS)(delayed(fit_save)(CV / "models" / f"f{k}_structured_s{s}.pt", "structured", s,
                                                lambda k=k: noisy_runs_table([x for x, f in zip(segs, folds) if f != k]))
                              for k, s in jobs)
    rows = []
    for k in range(5):
        models = {s: StructuredV2.load(CV / "models" / f"f{k}_structured_s{s}.pt") for s in SEEDS}
        for seg in (x for x, f in zip(segs, folds) if f == k):
            ecg_t, ppg_t = seg.ecg_times_s, seg.ppg_times_s
            if not pieces(ppg_t):
                continue
            bad = {}

            def mask(ii):
                key = (ii[0], ii[-1])
                if key not in bad:
                    bad[key] = ~clean_ibi_nan(np.diff(ecg_t[ii]) * 1000)[1]
                return bad[key]

            ecg = [np.where(mask(ii), np.nan, np.diff(ecg_t[ii]) * 1000) for ii in pieces(ppg_t)]
            ref = pooled(ecg)
            for s, m in models.items():
                for hrv_from, got in (("post_clean", posterior(m, ppg_t, mask)),
                                      ("post_raw", posterior(m, ppg_t, mask, clean=False))):
                    rows.append({"segment": seg.name, "seed": s, "fold": k, "hrv_from": hrv_from,
                                 **{f"abs_err_{q}": abs(got[q] - ref[q]) for q in ref},
                                 "err_rmssd_ms": got["rmssd_ms"] - ref["rmssd_ms"]})
                b = [r for r in evaluate(seg, {"m": m}) if r["stage"] == "m"]
                for r in b:
                    rows.append({"segment": seg.name, "seed": s, "fold": k, "hrv_from": "beat_times",
                                 "abs_err_rmssd_ms": r["abs_err_rmssd_ms"], "abs_err_sdnn_ms": r["abs_err_sdnn_ms"],
                                 "abs_err_mean_hr_bpm": r["abs_err_mean_hr_bpm"],
                                 "beat_time_rmse_ms": r.get("beat_time_rmse_ms")})
        print(f"  fold {k} scored", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "cv_by_window.csv", index=False)


def report_cv():
    d = pd.read_csv(OUT / "cv_by_window.csv")
    cv = pd.read_csv(CV / "by_window.csv")
    info = cv.drop_duplicates("segment").set_index("segment")
    clean = ((info.n_runs == 1) & (info.coverage >= 0.95))
    per = d.groupby(["hrv_from", "segment"])[["abs_err_rmssd_ms", "abs_err_sdnn_ms"]].mean()
    cal = cv[cv.kind == "calibrated"].groupby("segment")[["abs_err_rmssd_ms", "abs_err_sdnn_ms"]].mean()
    cnn = cv[cv.kind == "cnn"].groupby("segment")[["abs_err_rmssd_ms", "abs_err_sdnn_ms"]].mean()
    print("\n== less strict CV: theory filter, mean over windows (seeds averaged per window)")
    rows = []
    for name, sub in [("all", None), ("uninterrupted", True), ("other", False)]:
        for src in per.index.get_level_values(0).unique():
            x = per.loc[src]
            if sub is not None:
                x = x[x.index.map(clean).fillna(False) == sub]
            j = pd.concat([x.abs_err_rmssd_ms.rename("s"), cal.abs_err_rmssd_ms.rename("c"),
                           cnn.abs_err_rmssd_ms.rename("n")], axis=1).dropna()
            rows.append({"subset": name, "hrv_from": src, "n": len(j), "theory_rmssd": j.s.mean(),
                         "calibrated_rmssd": j.c.mean(), "cnn_rmssd": j.n.mean(),
                         "p_vs_cal": wilcoxon(j.s, j.c).pvalue, "better_than_cal_pct": 100 * np.mean(j.s < j.c),
                         "theory_sdnn": x.abs_err_sdnn_ms.reindex(j.index).mean(),
                         "calibrated_sdnn": cal.abs_err_sdnn_ms.reindex(j.index).mean()})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "cv_summary.csv", index=False)
    print(r.to_string(index=False))
    sg = d[d.hrv_from == "post_clean"].groupby("segment").err_rmssd_ms.mean()
    print(f"  posterior (clean) signed RMSSD error: mean {sg.mean():+.2f}, median {sg.median():+.2f} ms")


# ---------------------------------------------------------------- wearable
def wearable_records():
    import wfdb

    from ppg2ecg.detection import detect_ppg_peaks, match_ppg_to_ecg
    from ppg_polarity import decide
    from per_beat_noise import align
    from ptt_to_vitaldb import PTT
    from ppg2ecg.dataset import Segment

    cache = OUT / "wearable_inputs_v2.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    recs = {}
    for rec in [ln.strip() for ln in open(PTT / "RECORDS") if ln.strip() and ln.strip() != "s13_walk"]:
        r = wfdb.rdrecord(str(PTT / rec))
        fs = float(r.fs)
        R = np.asarray(wfdb.rdann(str(PTT / rec), "atr").sample, int)
        sig = {c: r.p_signal[:, r.sig_name.index(c)] for c in CHS}
        p2 = detect_ppg_peaks(sig["pleth_2"], fs, polarity="inverted")
        t2 = p2 / fs
        offs = {}
        for c in CHS:
            if c != "pleth_2":
                tc = detect_ppg_peaks(sig[c], fs, polarity=decide(sig[c], fs)["skew"]) / fs
                o = pd.Series(align(t2, tc))
                offs[c] = o - o.rolling(9, center=True, min_periods=3).median()
        O = pd.DataFrame(offs) * 1000
        disagree = float(np.nanmean(np.nanmean(O.to_numpy() ** 2, axis=1)))
        # robust estimate of pleth_2's own jitter variance: per beat the median offset of the other channels
        # (~ -e_2 + a robust average of their own jitter), then (1.4826 MAD)^2 over beats
        med = np.nanmedian(O.to_numpy(), axis=1)
        med = med[np.isfinite(med)]
        robust = float((1.4826 * np.median(np.abs(med - np.median(med)))) ** 2) if len(med) > 30 else np.nan
        m = O.copy()
        m["pleth_2"] = 0.0
        fused6 = t2 + np.nan_to_num(m.mean(axis=1).to_numpy() / 1000)
        pairs = match_ppg_to_ecg(R, p2, fs)
        recs[rec] = {"fs": fs, "R": R, "t": {"pleth2": t2, "fused6": fused6}, "disagree": disagree, "robust": robust,
                     "seg": Segment(name=rec, fs=fs, ecg_r_idx=pairs[:, 0], ppg_peak_idx=pairs[:, 1])}
    pd.to_pickle(recs, cache)
    return recs


def ecg_ref(v):
    from ppg2ecg.hrv import hrv_metrics
    R, fs = v["R"], v["fs"]
    ibi = clean_ibi_nan(np.diff(R / fs) * 1000.0)[0]
    return hrv_metrics(R[1:] / fs, ibi, frequency=False)


def wearable_rows(rec, v, setting, m, th_fn_for=None, extra=None, inputs=("pleth2",)):
    from ptt_external import e2e_rows
    ref = ecg_ref(v)
    out = []
    for inp in inputs:
        t = v["t"][inp]
        got = posterior(m, t, th_fn_for=th_fn_for)
        out.append({"record": rec, "activity": rec.split("_")[1], "setting": setting, "input": inp,
                    "hrv_from": "posterior", "err_rmssd_ms": got["rmssd_ms"] - ref["rmssd_ms"],
                    "abs_err_rmssd_ms": abs(got["rmssd_ms"] - ref["rmssd_ms"]),
                    "abs_err_sdnn_ms": abs(got["sdnn_ms"] - ref["sdnn_ms"]), **(extra or {})})
        if th_fn_for is None:
            fs = v["fs"]
            for r in e2e_rows(rec, "pleth_2", t * fs, v["R"], fs, {"m": m}):
                if r["stage"] == "m":
                    out.append({"record": rec, "activity": rec.split("_")[1], "setting": setting, "input": inp,
                                "hrv_from": "beat_times", "err_rmssd_ms": r["err_rmssd_ms"],
                                "abs_err_rmssd_ms": r["abs_err_rmssd_ms"], "abs_err_sdnn_ms": r["abs_err_sdnn_ms"]})
    return out


def loso_fit(s, recs, vitaldb, setting):
    path = OUT / "models" / f"loso_{setting}_{s}.pt"
    if path.exists():
        return StructuredV2.load(path)
    torch.set_num_threads(4)
    train = noisy_runs_table([v["seg"] for k, v in recs.items() if k.split("_")[0] != s])
    if setting == "vitaldb+wearable":
        train = pd.concat([vitaldb[train.columns], train], ignore_index=True)
    m = make("structured", 42).fit(train)
    m.save(path)
    return m


def subjects_of(recs):
    return sorted({k.split("_")[0] for k in recs}, key=lambda s: int(s[1:]))


def part_wearable():
    recs = wearable_records()
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    vitaldb = noisy_runs_table(load_cohort(NOISY))
    subs = subjects_of(recs)
    t0 = time.time()
    for setting in ("wearable", "vitaldb+wearable"):
        Parallel(n_jobs=JOBS)(delayed(loso_fit)(s, recs, vitaldb, setting) for s in subs)
        print(f"  {setting} LOSO models trained ({time.time() - t0:.0f} s)", flush=True)
    rows = []
    allm = StructuredV2.load(CV / "models" / "all_structured_s42.pt")
    for s in subs:
        ms = {"wearable": StructuredV2.load(OUT / "models" / f"loso_wearable_{s}.pt"),
              "vitaldb+wearable": StructuredV2.load(OUT / "models" / f"loso_vitaldb+wearable_{s}.pt"),
              "vitaldb": allm}
        for rec, v in recs.items():
            if rec.split("_")[0] == s:
                for setting, m in ms.items():
                    rows += wearable_rows(rec, v, setting, m, inputs=("pleth2", "fused6"))
    pd.DataFrame(rows).to_csv(OUT / "wearable_by_record.csv", index=False)


def report_wearable():
    d = pd.read_csv(OUT / "wearable_by_record.csv")
    pd.set_option("display.width", 220, "display.float_format", "{:.2f}".format)
    print("\n== wearable LOSO end to end, theory filter: RMSSD error (ms), median over records")
    print(d.groupby(["input", "setting", "hrv_from", "activity"]).agg(abs=("abs_err_rmssd_ms", "median"),
                                                                      signed=("err_rmssd_ms", "median"))
          .unstack("activity").to_string())


# ---------------------------------------------------------------- gate: channel-measured jitter variance
def th_fn_factory(sigma2, moment):
    def for_piece(ppg_ibi):
        mssd_p = float(np.mean(np.diff(clean_ibi(ppg_ibi)) ** 2))

        def th_fn(th, net):
            th = th.clone()
            th[3] = float(np.log(max(sigma2, 1e-3)))
            if moment:
                f, zz, S_E, _ = net.spectra(th, 1024)
                mssd_e = 2 * torch.trapezoid(torch.abs(1 - zz) ** 2 * S_E, f)   # MSSD implied by q
                target = max(mssd_p - 6 * sigma2, 0.05 * mssd_p)
                th[2] = th[2] + torch.log(torch.tensor(target) / mssd_e)
            return th
        return th_fn
    return for_piece


def gate_subject(s, recs):
    torch.set_num_threads(1)
    ms = {"vitaldb": StructuredV2.load(CV / "models" / "all_structured_s42.pt"),
          "vitaldb+wearable": StructuredV2.load(OUT / "models" / f"loso_vitaldb+wearable_{s}.pt")}
    rows = []
    for rec, v in recs.items():
        for setting, m in ms.items():
            for variant in ("sigma", "moment"):
                for k in KAPPA:
                    rows += wearable_rows(rec, v, setting, m, th_fn_for=th_fn_factory(k * v[NOISE], variant == "moment"),
                                          extra={"variant": variant, "kappa": k}, inputs=("pleth2", "fused6"))
    return rows


def part_gate():
    recs = wearable_records()
    subs = subjects_of(recs)
    rows = sum(Parallel(n_jobs=JOBS)(delayed(gate_subject)(s, {r: v for r, v in recs.items() if r.split("_")[0] == s})
                                     for s in subs), [])
    print(f"  gate grid: {len(subs)} subjects", flush=True)
    g = pd.DataFrame(rows)
    g["subject"] = g.record.str.split("_").str[0]
    g.to_csv(OUT / f"gate_grid{SUFFIX}.csv", index=False)


def report_gate():
    g = pd.read_csv(OUT / f"gate_grid{SUFFIX}.csv")
    out = []
    for (setting, inp, variant), x in g.groupby(["setting", "input", "variant"]):
        for s in x.subject.unique():
            tr = x[x.subject != s].groupby("kappa").abs_err_rmssd_ms.mean()
            k = tr.idxmin()
            te = x[(x.subject == s) & (x.kappa == k)]
            out += [{**r, "kappa_fit": k} for r in te.to_dict("records")]
    o = pd.DataFrame(out)
    o.to_csv(OUT / f"gate_loso{SUFFIX}.csv", index=False)
    pd.set_option("display.width", 220, "display.float_format", "{:.2f}".format)
    print("\n== theory filter + channel-measured jitter variance (kappa LOSO): RMSSD error (ms), median over records")
    print(o.groupby(["setting", "input", "variant", "activity"]).agg(abs=("abs_err_rmssd_ms", "median"),
                                                                     signed=("err_rmssd_ms", "median"),
                                                                     kappa=("kappa_fit", "median"))
          .unstack("activity").to_string())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if "cv" in PARTS:
        part_cv()
        report_cv()
        print(f"  cv done ({time.time() - t0:.0f} s)", flush=True)
    if "wearable" in PARTS:
        part_wearable()
        report_wearable()
        print(f"  wearable done ({time.time() - t0:.0f} s)", flush=True)
    if "gate" in PARTS:
        part_gate()
        report_gate()


if __name__ == "__main__":
    main()
