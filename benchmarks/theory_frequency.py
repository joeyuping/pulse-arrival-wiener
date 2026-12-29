#!/usr/bin/env python3
"""Frequency-domain HRV of the theory filter: beat-time spectrum vs posterior (square-root Wiener) spectrum, batch
(FFT) form and causal (fixed-lag Kalman, ppg2ecg.theory_causal) form.

End to end against an NN-edited ECG reference (morphology-edited for VitalDB), metrics from ppg2ecg.hrv:
    vitaldb   less strict cohort, 884 windows, patient 5-fold CV models (theory f{k}_structured_s42, calibrated
              f{k}_calibrated_s42), detected PPG peaks; by rhythm class (% intervals edited: <5 / 5-20 / >=20)
    wearable  22 adults x sit/walk/run, leave-one-subject-out theory models, pleth_2, with the validity gate
    PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper PYTHONPATH="src;benchmarks" python benchmarks/theory_frequency.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import wfdb
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

from devmodels import NOISY, RESULTS
from ppg2ecg.dataset import load_cohort
from ppg2ecg.detection import detect_ppg_peaks
from ppg2ecg.hrv import hrv_metrics
from ppg2ecg.model import DeviationModel, load_model
from ppg2ecg.pipeline import correct_beat_times
from ppg2ecg.quality import ppg_beat_quality
from ppg2ecg.theory_causal import causal_hrv
from ptt_to_vitaldb import PTT
from vitaldb_cv_e2e import detections, nn_edit

OUT = RESULTS / "theory_frequency"
K = ["lf_power_ms2", "hf_power_ms2", "total_power_ms2", "lf_hf_ratio", "hf_norm_pct", "rmssd_ms", "sdnn_ms"]
CV = RESULTS / "vitaldb_cv" / "models"


def outputs(models, t, valid=None):
    out = {}
    for lab, m in models.items():
        post = "median3" if lab == "median-3" else "clean"
        h = correct_beat_times(m, t, valid=valid, post=post).hrv()
        if "hrv_estimator" in h:
            out[f"{lab} beats"] = {k: h.get(f"{k}_from_beats", h[k]) for k in K}
            out[f"{lab} posterior"] = {k: h[k] for k in K}
            hc = causal_hrv(m, t, valid=valid)["hrv"]
            out[f"{lab} causal"] = {k: hc.get(k, np.nan) for k in K}
        else:
            out[lab] = {k: h[k] for k in K}
    return out


def vitaldb_one(name, k):
    fs, R, P, C = detections(name)
    if len(R) < 60 or len(P) < 60:
        return []
    nn = nn_edit(np.diff(R) / fs * 1000)
    odd = ~(np.nan_to_num(C, nan=0.0) >= 0.85)
    nn[odd[1:] | odd[:-1]] = np.nan
    ref = hrv_metrics(R[1:] / fs, nn)
    pct = 100 * np.mean(~np.isfinite(nn))
    models = {"no correction": DeviationModel("zero"), "median-3": DeviationModel("zero"),
              "cnn": load_model(CV / f"f{k}_cnn_s42.pt"), "calibrated": load_model(CV / f"f{k}_calibrated_s42.pt"),
              "theory": load_model(CV / f"f{k}_structured_s42.pt")}
    return [{"data": "vitaldb", "unit": name, "group": "sinus" if pct < 5 else "ectopy" if pct < 20 else "irregular",
             "method": lab, **{f"err_{q}": v[q] - ref[q] for q in K}} for lab, v in outputs(models, P / fs).items()]


def wearable_one(rec):
    subj, act = rec.split("_")
    r = wfdb.rdrecord(str(PTT / rec))
    R = np.asarray(wfdb.rdann(str(PTT / rec), "atr").sample, int)
    fs = float(r.fs)
    ref = hrv_metrics(R[1:] / fs, nn_edit(np.diff(R) / fs * 1000))
    x = -r.p_signal[:, r.sig_name.index("pleth_2")]
    pk = detect_ppg_peaks(x, fs, polarity="as_recorded")
    valid, _ = ppg_beat_quality(x, fs, pk)
    models = {"no correction": DeviationModel("zero"),
              "theory": load_model(RESULTS / "structured_posterior" / "models" / f"loso_wearable_{subj}.pt")}
    return [{"data": "wearable", "unit": rec, "group": act, "method": lab, **{f"err_{q}": v[q] - ref[q] for q in K}}
            for lab, v in outputs(models, pk / fs, valid).items()]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    segs = load_cohort(NOISY)
    jobs = []
    for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
        jobs += [(segs[i].name, k) for i in te]
    rows = sum(Parallel(n_jobs=int(os.environ.get("PPG2ECG_JOBS", str(os.cpu_count()))))(delayed(vitaldb_one)(n, k) for n, k in jobs), [])
    recs = [ln.strip() for ln in open(PTT / "RECORDS") if ln.strip() and ln.strip() != "s13_walk"]
    rows += sum(Parallel(n_jobs=int(os.environ.get("PPG2ECG_JOBS", str(os.cpu_count()))))(delayed(wearable_one)(r) for r in recs), [])
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "errors.csv", index=False)
    report(d)


def report(d=None):
    d = pd.read_csv(OUT / "errors.csv") if d is None else d
    pd.set_option("display.width", 250, "display.float_format", "{:.2f}".format)
    order = ["no correction", "median-3", "cnn", "calibrated", "theory beats", "theory posterior", "theory causal"]
    for data, groups in (("vitaldb", ["sinus", "ectopy", "irregular"]), ("wearable", ["sit", "walk", "run"])):
        x = d[d.data == data]
        for stat, fn in (("median |error|", lambda v: np.nanmedian(np.abs(v))), ("median signed error", lambda v: np.nanmedian(v))):
            t = x.groupby(["group", "method"])[[f"err_{k}" for k in K]].agg(fn)
            t.columns = [c.removeprefix("err_") for c in t.columns]
            t = t.reindex([(g, m) for g in groups for m in order if (g, m) in t.index])
            print(f"\n== {data}: {stat}  (n per group: {x.drop_duplicates('unit').group.value_counts().to_dict()})")
            print(t.to_string())


if __name__ == "__main__":
    main()
