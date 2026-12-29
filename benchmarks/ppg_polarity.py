#!/usr/bin/env python3
"""PPG-only polarity: can the sensor orientation be chosen without the ECG?

The cohorts were built with the ECG-assisted rule (vitaldb_cohort.select_ppg_polarity_with_ecg: the orientation
whose peaks match the R peaks with a stable, physiological delay). That rule is the reference here. Candidate
PPG-only rules, each choosing between the two peak trains of detection.ppg_peak_candidates:

    detector   current default (detect_ppg_peaks polarity="auto"): more peaks + higher prominence
    skew       the orientation in which the band-passed signal is positively skewed (sharp systolic peaks)
    upstroke   the orientation with the shorter rise: median (peak - preceding foot) / (next foot - preceding foot)
               is smaller when the peaks are true systolic peaks (fast upstroke, slow diastolic decay)
    vote       upstroke, unless skew disagrees and the upstroke margin is small (|frac - 0.5| < 0.05)

A wrong choice matters only if the two peak trains differ; 'same_train' is the fraction of the chosen peaks that
are within 20 ms of the reference train (near 1 for symmetric pulses where either orientation gives the same beats).
Note the ECG-assisted 'inverted' choice often selects the pulse foot of an upright waveform (tighter delay), so
the reference is a fiducial choice as much as an orientation. The decisive metric is therefore the end-to-end HRV
error (ptt_external.e2e_rows, calibrated model, no ECG in the PPG path) obtained with each rule's peak train:
fold models for the strict windows, strict-trained models for less strict windows of new patients and the
wearable records.

Data: every stored VitalDB window (strict and less strict) and every wearable record x PPG channel.

    PYTHONPATH="src;benchmarks" PPG2ECG_RESULTS=results/paper python benchmarks/ppg_polarity.py
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy.stats import skew

from devmodels import NOISY, POST, RESULTS, STRICT, dev_models, fold_models
from ppg2ecg.dataset import build_table, load_cohort, load_segment
from ppg2ecg.evaluation import case_folds
from ptt_external import e2e_rows
from ppg2ecg.detection import bandpass, detect_ecg_r, ppg_peak_candidates
from ppg2ecg.vitaldb_cohort import select_ppg_polarity_with_ecg

OUT = RESULTS / "ppg_polarity"
PTT = os.environ.get("PPG2ECG_PTT", "data/pulse_transit_time_ppg")


def rise_fraction(y: np.ndarray, peaks: np.ndarray) -> float:
    """Median share of each inter-peak cycle spent rising into the next peak."""
    if len(peaks) < 4:
        return np.nan
    feet = np.array([a + int(np.argmin(y[a:b])) for a, b in zip(peaks[:-1], peaks[1:])])
    rise, cycle = peaks[1:] - feet, peaks[1:] - peaks[:-1]
    return float(np.median(rise / cycle))


def same_train(a: np.ndarray, b: np.ndarray, fs: float) -> float:
    if len(a) == 0 or len(b) == 0:
        return 0.0
    j = np.clip(np.searchsorted(b, a), 1, len(b) - 1)
    return float(np.mean(np.minimum(np.abs(b[j] - a), np.abs(b[j - 1] - a)) <= 0.02 * fs))


def decide(ppg: np.ndarray, fs: float) -> dict:
    cands = {name: (peaks, score) for peaks, name, score in ppg_peak_candidates(ppg, fs)}
    y = bandpass(ppg, 0.5, 8.0, fs)
    sk = float(skew(y[np.isfinite(y)]))
    frac = {n: rise_fraction(s * y, cands[n][0]) for n, s in (("as_recorded", 1.0), ("inverted", -1.0))}
    up = "as_recorded" if np.nan_to_num(frac["as_recorded"], nan=1) <= np.nan_to_num(frac["inverted"], nan=1) else "inverted"
    sk_pick = "as_recorded" if sk > 0 else "inverted"
    margin = abs(np.nan_to_num(frac[up], nan=0.5) - 0.5)
    vote = up if (sk_pick == up or margin >= 0.05) else sk_pick
    return {"detector": max(cands, key=lambda n: cands[n][1]), "skew": sk_pick, "upstroke": up, "vote": vote,
            "skewness": sk, "rise_frac_as_recorded": frac["as_recorded"], "rise_frac_inverted": frac["inverted"],
            "_peaks": {n: c[0] for n, c in cands.items()}}


RULES = ("reference", "detector", "skew", "upstroke", "vote")


def evaluate(name, ppg, ecg, fs, cohort, model=None, **extra):
    R = detect_ecg_r(ecg, fs)
    if len(R) < 30:
        return None
    _, ref = select_ppg_polarity_with_ecg(ppg, R, fs)
    d = decide(ppg, fs)
    peaks = d.pop("_peaks")
    d["reference"] = ref
    row = {"record": name, "cohort": cohort, **extra, **d}
    for rule in RULES[1:]:
        row[f"{rule}_correct"] = d[rule] == ref
        row[f"{rule}_same_train"] = same_train(peaks[d[rule]], peaks[ref], fs)
    if model is not None:
        err = {}
        for pol, pk in peaks.items():
            if len(pk) >= 60:
                for r in e2e_rows(name, "pleth", pk, R, fs, {"calibrated": model}, post=POST):
                    if r["stage"] in ("raw_ppg", "calibrated"):
                        err[(pol, r["stage"])] = (r["abs_err_rmssd_ms"], r["abs_err_sdnn_ms"])
        for rule in RULES:
            for stage in ("raw_ppg", "calibrated"):
                e = err.get((d[rule], stage), (np.nan, np.nan))
                row[f"{rule}_{stage}_rmssd_err"], row[f"{rule}_{stage}_sdnn_err"] = e
    return row


def main():
    import wfdb

    OUT.mkdir(parents=True, exist_ok=True)
    segs = load_cohort(STRICT, one_per_subject=True)
    table = build_table(segs)
    folds = case_folds(table, 5)
    fold_of = dict(zip(table.case, folds))
    fm = {k: fold_models(table, folds, k)["calibrated"] for k in range(5)}
    full = dev_models(seeds=(42,), kinds=("calibrated",))["calibrated_s42"]
    strict_subjects = {s.subject for s in load_cohort(STRICT, one_per_subject=False)}
    rows = []
    for cohort, folder in (("strict", STRICT), ("less_strict", NOISY)):
        cohort_segs = {s.name: s for s in load_cohort(folder, one_per_subject=False)}
        paths = sorted(folder.glob("*.npz"))
        for i, p in enumerate(paths, 1):
            s = load_segment(p, load_waveforms=True)
            if cohort == "strict":
                model = fm[fold_of[s.name]] if s.name in fold_of else None
            else:
                model = full if cohort_segs[s.name].subject not in strict_subjects else None
            r = evaluate(s.name, s.ppg, s.ecg, s.fs, cohort, model=model)
            if r:
                rows.append(r)
            if i % 200 == 0:
                print(f"  {cohort} {i}/{len(paths)}", flush=True)
    for rec in [ln.strip() for ln in open(f"{PTT}/RECORDS") if ln.strip()]:
        r = wfdb.rdrecord(f"{PTT}/{rec}")
        ecg = r.p_signal[:, r.sig_name.index("ecg")]
        for ch in [c for c in r.sig_name if c.startswith("pleth")]:
            row = evaluate(rec, r.p_signal[:, r.sig_name.index(ch)], ecg, float(r.fs), "wearable", channel=ch,
                           activity=rec.split("_")[1], model=full)
            if row:
                rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "by_record.csv", index=False)
    pd.set_option("display.width", 220, "display.float_format", "{:.3f}".format)
    cols = [f"{r}_{m}" for r in ("detector", "skew", "upstroke", "vote") for m in ("correct", "same_train")]
    s = d.groupby("cohort")[cols].mean()
    s.insert(0, "n", d.groupby("cohort").size())
    s.insert(1, "inverted_ref", d.groupby("cohort").reference.apply(lambda x: (x == "inverted").mean()))
    print("\n== agreement with the ECG-assisted orientation (fraction of windows / record-channels)")
    print(s.to_string())
    s.to_csv(OUT / "summary.csv")
    w = d[d.cohort == "wearable"].groupby("channel")[["reference"]].agg(lambda x: x.value_counts().to_dict())
    print("\n== wearable reference orientation by channel")
    print(w.to_string())
    print(d[d.cohort == "wearable"].groupby("channel")[[c for c in cols if c.endswith("correct")]].mean().to_string())
    e = d.dropna(subset=["reference_calibrated_rmssd_err"])
    out = []
    for (c, ch), g in e.groupby(["cohort", e.get("channel", pd.Series(index=e.index)).fillna("-")]):
        for rule in RULES:
            out.append({"cohort": c, "channel": ch, "rule": rule, "n": len(g),
                        "raw_rmssd_med": g[f"{rule}_raw_ppg_rmssd_err"].median(),
                        "cal_rmssd_mean": g[f"{rule}_calibrated_rmssd_err"].mean(),
                        "cal_rmssd_med": g[f"{rule}_calibrated_rmssd_err"].median(),
                        "cal_sdnn_med": g[f"{rule}_calibrated_sdnn_err"].median()})
    o = pd.DataFrame(out)
    o.to_csv(OUT / "summary_e2e.csv", index=False)
    print("\n== end-to-end HRV error with each rule's peak train (calibrated model)")
    print(o.set_index(["cohort", "channel", "rule"]).to_string())


if __name__ == "__main__":
    main()
