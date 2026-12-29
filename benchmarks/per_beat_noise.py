#!/usr/bin/env python3
"""Per-beat noise information for healthy adults: accelerometer and multi-channel PPG agreement (wearable dataset).

Interval statistics alone cannot tell "large true HRV + small jitter" (rest) from "small true HRV + large jitter"
(motion), so mixed-trained models over-correct at rest. Two direct, label-free noise measurements exist here:
    accelerometer   RMS of the high-passed (> 0.5 Hz) acceleration magnitude over the record
    channels        the other five PPG channels (2 sites x 3 wavelengths), aligned beat by beat to pleth_2:
                    their fast offsets o_c,n = (t_c - t_2) minus a 9-beat running median measure pleth_2's own
                    timing noise; mean_c o_c,n estimates -e_2,n

Variants (end to end on pleth_2 as before; models trained on VitalDB strict + less strict, 3 seeds):
    model            mixed calibrated model as is
    fused6 / fused3  beat time = average of the aligned beat times of all six / the three same-site channels,
                     then cleaning only (fused_clean) or the model (fused_model)
    gate_acc         correction scaled by g = sigmoid(a + b log acc_rms), (a, b) fitted leave-one-subject-out
    gate_channels    label-free variance targeting: jitter variance s2 = kappa x mean squared channel disagreement;
                     g is chosen so the corrected MSSD equals PPG MSSD - 6 s2 (white jitter enters the successive
                     IBI differences with variance 6 s2); kappa fitted leave-one-subject-out
    fused6 + gate_channels

The gates are evaluated through a precomputed grid of g (error of each record at g = 0, 0.05, ..., 1).

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper python benchmarks/per_beat_noise.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import wfdb
from scipy import signal

from devmodels import RESULTS
from ppg2ecg.detection import detect_ppg_peaks
from ppg2ecg.ibi import clean_ibi
from ppg2ecg.model import load_model
from ppg2ecg.pipeline import split_runs
from ppg_polarity import decide
from ptt_external import e2e_rows
from ptt_to_vitaldb import PTT

OUT = RESULTS / "per_beat_noise"
CHS = ["pleth_1", "pleth_2", "pleth_3", "pleth_4", "pleth_5", "pleth_6"]
SAME_SITE = ["pleth_1", "pleth_3"]
GRID = np.round(np.linspace(0, 1, 21), 2)
SEEDS = (42, 1, 2)


class Scaled:
    """Base model's deviation scaled by g (g = 0: no correction)."""

    def __init__(self, base, g):
        self.base, self.g = base, g

    def predict_deviation(self, t):
        return self.g * self.base.predict_deviation(t)


def align(t2, tc, tol=0.15):
    j = np.clip(np.searchsorted(tc, t2), 1, len(tc) - 1)
    near = np.where(np.abs(tc[j] - t2) < np.abs(tc[j - 1] - t2), j, j - 1)
    off = tc[near] - t2
    off[np.abs(off) > tol] = np.nan
    return off


def runs_mssd(t, dev_ms=None, g=0.0):
    """MSSD (ms^2) of cleaned IBIs within PPG runs, after subtracting g x deviation."""
    run = split_runs(t)
    A = B = C = 0.0
    n = 0
    for r in np.unique(run[run >= 0]):
        idx = run == r
        tt = t[idx] * 1000
        ibi = clean_ibi(np.diff(tt))
        di = np.diff(ibi)
        if dev_ms is None:
            A += np.sum(di**2)
            n += len(di)
            continue
        dd = np.diff(np.diff(dev_ms[idx]))
        A += np.sum(di**2)
        B += np.sum(di * dd)
        C += np.sum(dd**2)
        n += len(di)
    if n == 0:
        return (np.nan,) if dev_ms is None else (np.nan, np.nan, np.nan)
    return (A / n,) if dev_ms is None else (A / n, B / n, C / n)


def record_data(rec, models):
    r = wfdb.rdrecord(str(PTT / rec))
    fs = float(r.fs)
    R = np.asarray(wfdb.rdann(str(PTT / rec), "atr").sample, int)
    sig = {c: r.p_signal[:, r.sig_name.index(c)] for c in CHS}
    p2 = detect_ppg_peaks(sig["pleth_2"], fs, polarity="inverted")
    t2 = p2 / fs
    offs = {}
    for c in CHS:
        if c == "pleth_2":
            continue
        pol = decide(sig[c], fs)["skew"]
        tc = detect_ppg_peaks(sig[c], fs, polarity=pol) / fs
        o = pd.Series(align(t2, tc))
        offs[c] = o - o.rolling(9, center=True, min_periods=3).median()
    O = pd.DataFrame(offs) * 1000                                     # ms, fast offsets vs pleth_2
    acc = np.sqrt(sum(r.p_signal[:, r.sig_name.index(a)] ** 2 for a in ("a_x", "a_y", "a_z")))
    b, a = signal.butter(2, 0.5 / (fs / 2), "high")
    acc_rms = float(np.sqrt(np.mean(signal.filtfilt(b, a, acc) ** 2)))
    disagree = float(np.nanmean(np.nanmean(O.to_numpy() ** 2, axis=1)))     # mean squared offset (ms^2)
    # fused beat times (fast offsets averaged; pleth_2 itself counted with offset 0)
    def fused(cols):
        m = O[cols].copy()
        m["pleth_2"] = 0.0
        return p2 + np.nan_to_num(m.mean(axis=1).to_numpy() / 1000 * fs)
    inputs = {"pleth2": p2, "fused6": fused([c for c in CHS if c != "pleth_2"]), "fused3": fused(SAME_SITE)}
    rows = []
    for inp, pk in inputs.items():
        t = pk / fs
        mssd_p = runs_mssd(t)[0]
        if not np.isfinite(mssd_p):
            continue
        for mname, base in models.items():
            dev = np.zeros(len(t))
            run = split_runs(t)
            for rr in np.unique(run[run >= 0]):
                dev[run == rr] = base.predict_deviation(t[run == rr])
            A, B, C = runs_mssd(t, dev, 1.0)
            grid = {f"g{g:.2f}": Scaled(base, g) for g in GRID}
            for row in e2e_rows(rec, "pleth_2", pk, R, fs, grid, post="clean"):
                if row["stage"].startswith("g"):
                    rows.append({"record": rec, "input": inp, "model": mname, "g": float(row["stage"][1:]),
                                 "err": row["err_rmssd_ms"], "abs": row["abs_err_rmssd_ms"],
                                 "abs_sdnn": row["abs_err_sdnn_ms"], "acc_rms": acc_rms, "disagree": disagree,
                                 "mssd_ppg": mssd_p, "A": A, "B": B, "C": C, "ecg_rmssd": row["ecg_rmssd_ms"]})
    return rows


def g_variance_target(row, kappa):
    """g with corrected MSSD = PPG MSSD - 6 s2, s2 = kappa x disagreement (closed form, MSSD(g) = A - 2gB + g^2 C)."""
    target = max(row.mssd_ppg - 6 * kappa * row.disagree, 0.05 * row.mssd_ppg)
    A, B, C = row.A, row.B, row.C
    disc = B * B - C * (A - target)
    if C <= 0 or disc < 0:
        return 1.0
    return float(np.clip((B - np.sqrt(disc)) / C, 0, 1))


_CACHE: dict = {}


def lookup(grid_rows, g):
    """Interpolated |RMSSD error| and signed error of one record at gain g."""
    key = id(grid_rows)
    if key not in _CACHE:
        s = grid_rows.sort_values("g")
        _CACHE[key] = (s.g.to_numpy(), s["abs"].to_numpy(), s.err.to_numpy(), grid_rows)
    gx, ab, er, _ = _CACHE[key]
    return np.interp(g, gx, ab), np.interp(g, gx, er)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import os
    src = os.environ.get("NOISE_MODELS", "vitaldb_cv")       # models trained on the whole VitalDB cohort
    if src == "vitaldb_cv":
        models = {f"calibrated_s{s}": load_model(RESULTS / "vitaldb_cv" / "models" / f"all_calibrated_s{s}.pt")
                  for s in SEEDS}
    else:
        mt = RESULTS / "mixed_training" / "models"
        models = {f"calibrated_mixed_s{s}": load_model(mt / f"C_mixed_calibrated_s{s}.pt") for s in SEEDS}
    recs = [ln.strip() for ln in open(PTT / "RECORDS") if ln.strip() and ln.strip() != "s13_walk"]
    rows = []
    for i, rec in enumerate(recs, 1):
        rows += record_data(rec, models)
        print(f"  {i}/{len(recs)} {rec}", flush=True)
    d = pd.DataFrame(rows)
    d["subject"] = d.record.str.split("_").str[0]
    d["activity"] = d.record.str.split("_").str[1]
    d.to_csv(OUT / "grid.csv", index=False)
    evaluate(d)


def evaluate(d):
    out = []
    keys = ["record", "input", "model"]
    groups = {k: v for k, v in d.groupby(keys)}

    class _Per:
        def get_group(self, k):
            return groups[k]

        def __iter__(self):
            return iter(groups.items())

    per = _Per()
    meta = d.groupby(keys).first()[["subject", "activity", "acc_rms", "disagree", "mssd_ppg", "A", "B", "C"]]
    subjects = sorted(d.subject.unique())
    A_GRID = np.linspace(-6, 6, 25)
    B_GRID = np.linspace(-4, 4, 33)
    K_GRID = np.round(np.linspace(0, 3, 31), 2)
    for (rec, inp, mname), g in per:
        m = meta.loc[(rec, inp, mname)]
        for label, gval in (("g=1 (model)", 1.0), ("g=0 (clean only)", 0.0)):
            a, s = lookup(g, gval)
            out.append({"record": rec, "input": inp, "model": mname, "method": label, "abs": a, "err": s, "g": gval})
    # leave-one-subject-out gates
    for inp in d.input.unique():
        dm = meta.xs(inp, level="input")
        for subj in subjects:
            tr = dm[dm.subject != subj]
            te = dm[dm.subject == subj]
            # accelerometer gate
            best, bv = None, np.inf
            for a in A_GRID:
                for b in B_GRID:
                    gg = 1 / (1 + np.exp(-(a + b * np.log(tr.acc_rms))))
                    v = np.mean([lookup(per.get_group((r, inp, mm)), x)[0] for (r, mm), x in zip(tr.index, gg)])
                    if v < bv:
                        best, bv = (a, b), v
            # channel-disagreement variance targeting
            kbest, kv = None, np.inf
            for k in K_GRID:
                v = np.mean([lookup(per.get_group((r, inp, mm)), g_variance_target(row, k))[0]
                             for (r, mm), row in tr.iterrows()])
                if v < kv:
                    kbest, kv = k, v
            for (r, mm), row in te.iterrows():
                gr = per.get_group((r, inp, mm))
                ga = float(1 / (1 + np.exp(-(best[0] + best[1] * np.log(row.acc_rms)))))
                gc = g_variance_target(row, kbest)
                for label, gval, par in (("gate_acc", ga, best), ("gate_channels", gc, kbest)):
                    a, s = lookup(gr, gval)
                    out.append({"record": r, "input": inp, "model": mm, "method": label, "abs": a, "err": s,
                                "g": gval, "param": str(par)})
        print(f"  gates done for {inp}", flush=True)
    o = pd.DataFrame(out)
    o["activity"] = o.record.str.split("_").str[1]
    o.to_csv(OUT / "results.csv", index=False)
    pd.set_option("display.width", 220, "display.float_format", "{:.2f}".format)
    s = o.groupby(["input", "method", "activity"]).agg(abs=("abs", "median"), signed=("err", "median"),
                                                        g=("g", "median")).unstack("activity")
    print("\n== wearable end to end, RMSSD error (ms), median over record x seed")
    print(s.to_string())
    print("\nfitted gate parameters (LOSO, distinct values):")
    print(o[o.method.str.startswith("gate")].groupby(["input", "method"]).param.agg(lambda x: x.value_counts().index[:3].tolist()).to_string())


if __name__ == "__main__":
    main()
