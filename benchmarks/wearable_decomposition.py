#!/usr/bin/env python3
"""Wearable (PTT, 22 adults x sit/walk/run) HRV error, stage by stage: how much is noise removal, how much the model.

Same PPG peaks (pleth_2, inverted, systolic up) and the same reference (ECG R peaks, NN-edited) for every stage:
    raw                 all PPG intervals as detected
    raw + clean         + IBI artifact cleaning (pipeline post="clean": implausible / outlier intervals removed)
    raw + NN edit       + the reference's own NN editing rule applied to the PPG intervals
    gate                waveform validity gate only (beats in non-PPG segments dropped, runs split), no cleaning
    gate + clean        gate, then IBI cleaning                     -> all noise removal, no beat-time model
    theory              theory filter posterior HRV (LOSO wearable model; includes its own IBI cleaning)
    gate + theory       gate, then theory filter                    -> noise removal + model
Run: PPG2ECG_RESULTS=results/paper PYTHONPATH="src;benchmarks" python benchmarks/wearable_decomposition.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import wfdb
from scipy.stats import wilcoxon

from devmodels import RESULTS
from ppg2ecg.detection import detect_ppg_peaks
from ppg2ecg.hrv import hrv_metrics
from ppg2ecg.model import DeviationModel
from ppg2ecg.pipeline import correct_beat_times
from ppg2ecg.quality import ppg_beat_quality
from ptt_to_vitaldb import PTT
from structured_posterior import posterior
from structured_v2 import StructuredV2
from vitaldb_cv_e2e import nn_edit

FS = 500.0
OUT = RESULTS / "quality"
ZERO = DeviationModel("zero")
STAGES = ["raw", "raw + clean", "raw + NN edit", "gate", "gate + clean", "gate + NN edit", "theory", "gate + theory"]


def ibi_hrv(t, valid, post):
    res = correct_beat_times(ZERO, t, post="none" if post == "nn" else post, valid=valid)
    ibi = res.final_ibi_ms
    if post == "nn":
        ibi = ibi.copy()
        fin = np.isfinite(ibi)
        ibi[fin] = nn_edit(ibi[fin])          # NaN-marked intervals stay NaN; edit within the valid ones
    h = hrv_metrics(t[1:], ibi, frequency=False)
    return h["rmssd_ms"], h["sdnn_ms"], np.isfinite(ibi).mean()


def main():
    recs = [ln.strip() for ln in open(PTT / "RECORDS") if ln.strip() and ln.strip() != "s13_walk"]
    rows = []
    for rec in recs:
        subj, act = rec.split("_")
        r = wfdb.rdrecord(str(PTT / rec))
        R = np.asarray(wfdb.rdann(str(PTT / rec), "atr").sample, int)
        ref = hrv_metrics(R[1:] / FS, nn_edit(np.diff(R) / FS * 1000), frequency=False)
        x = -r.p_signal[:, r.sig_name.index("pleth_2")]
        pk = detect_ppg_peaks(x, FS, polarity="as_recorded")
        t = pk / FS
        valid, _ = ppg_beat_quality(x, FS, pk)
        m = StructuredV2.load(RESULTS / "structured_posterior" / "models" / f"loso_wearable_{subj}.pt")
        out = {
            "raw": ibi_hrv(t, None, "none"), "raw + clean": ibi_hrv(t, None, "clean"),
            "raw + NN edit": ibi_hrv(t, None, "nn"),
            "gate": ibi_hrv(t, valid, "none"), "gate + clean": ibi_hrv(t, valid, "clean"),
            "gate + NN edit": ibi_hrv(t, valid, "nn"),
        }
        for name, p in (("theory", t), ("gate + theory", t[valid])):
            h = posterior(m, p) if len(p) > 40 else {"rmssd_ms": np.nan, "sdnn_ms": np.nan}
            out[name] = (h["rmssd_ms"], h["sdnn_ms"], len(p) / len(t))
        for st, (rm, sd, kept) in out.items():
            rows.append({"record": rec, "activity": act, "stage": st, "rmssd": rm, "sdnn": sd, "kept": kept,
                         "ref_rmssd": ref["rmssd_ms"], "ref_sdnn": ref["sdnn_ms"],
                         "err_rmssd": rm - ref["rmssd_ms"], "err_sdnn": sd - ref["sdnn_ms"]})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "wearable_decomposition.csv", index=False)
    report(d)


def report(d):
    pd.set_option("display.width", 220, "display.float_format", "{:.1f}".format)
    acts = ["sit", "walk", "run"]
    for metric in ("rmssd", "sdnn"):
        d["abs"] = d[f"err_{metric}"].abs()
        t = d.pivot_table(index="stage", columns="activity", values="abs", aggfunc="median")[acts].loc[STAGES]
        s = d.pivot_table(index="stage", columns="activity", values=f"err_{metric}", aggfunc="median")[acts].loc[STAGES]
        k = d.pivot_table(index="stage", columns="activity", values="kept", aggfunc="median")[acts].loc[STAGES] * 100
        print(f"\n== {metric.upper()}: median |error| (ms) | median signed error | % of intervals used")
        print(pd.concat({"|err|": t, "signed": s, "kept %": k}, axis=1).to_string())
    print("\nreference RMSSD / SDNN (median ms):",
          d.drop_duplicates("record").groupby("activity")[["ref_rmssd", "ref_sdnn"]].median().loc[acts].round(1).to_dict("index"))
    d["abs"] = d.err_rmssd.abs()
    w = d.pivot_table(index=["record", "activity"], columns="stage", values="abs").reset_index()
    print("\n== paired Wilcoxon on RMSSD |error| (per activity)")
    for a, b in (("raw", "raw + clean"), ("raw + clean", "gate + clean"), ("gate + clean", "gate + NN edit"),
                 ("gate + clean", "gate + theory"), ("gate + NN edit", "gate + theory"), ("theory", "gate + theory")):
        line = []
        for act in acts:
            x = w[w.activity == act][[a, b]].dropna()
            p = wilcoxon(x[a], x[b]).pvalue if len(x) > 5 and (x[a] != x[b]).any() else np.nan
            line.append(f"{act} {x[a].median():.1f}->{x[b].median():.1f} p={p:.3g}")
        print(f"  {a:>15} vs {b:<15}  " + "   ".join(line))


if __name__ == "__main__":
    main()
