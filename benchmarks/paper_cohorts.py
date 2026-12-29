#!/usr/bin/env python3
"""Cohort characteristics (one window per patient) for the paper's Table 1; clinical data from api.vitaldb.net/cases
(cached in $PPG2ECG_CLINICAL, default data/vitaldb_clinical.csv; fetched from the API on the first run).

    PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper PYTHONPATH="src;benchmarks" python benchmarks/paper_cohorts.py
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from devmodels import NOISY, RESULTS, STRICT
from ppg2ecg.dataset import load_cohort
from ppg2ecg.hrv import hrv_metrics
from ppg2ecg.ibi import clean_ibi_nan


def clinical():
    p = Path(os.environ.get("PPG2ECG_CLINICAL", "data/vitaldb_clinical.csv"))
    if not p.exists():                                   # VitalDB clinical information (open data, api.vitaldb.net)
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv("https://api.vitaldb.net/cases").to_csv(p, index=False)
    return pd.read_csv(p).set_index("caseid")


CLIN = clinical()


def iqr(v, f="{:.1f}"):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    q = np.percentile(v, [50, 25, 75])
    return f"{f.format(q[0])} [{f.format(q[1])}--{f.format(q[2])}]"


def describe(segs):
    rows = []
    for s in segs:
        te, tp = s.ecg_times_s, s.ppg_times_s
        ibi = clean_ibi_nan(np.diff(te) * 1000)[0]
        h = hrv_metrics(te[1:], ibi, frequency=False)
        ie = np.diff(te)
        gaps = bool(np.any(ie > 1.6 * np.median(ie)))
        case = int(s.name.split("_")[0].removeprefix("case"))
        rows.append({"case": case, "hr": h["mean_hr_bpm"], "sdnn": h["sdnn_ms"], "rmssd": h["rmssd_ms"],
                     "delay": np.median(tp - te) * 1000, "gaps": gaps})
    d = pd.DataFrame(rows).join(CLIN, on="case")
    return {"windows": len(d), "patients": d.subjectid.nunique(), "age": iqr(d.age, "{:.0f}"),
            "female_pct": f"{100 * (d.sex == 'F').mean():.0f}", "general_anesthesia_pct": f"{100 * (d.ane_type == 'General').mean():.0f}",
            "emergency_pct": f"{100 * d.emop.mean():.0f}", "gaps_pct": f"{100 * d.gaps.mean():.0f}",
            "hr": iqr(d.hr, "{:.0f}"), "sdnn": iqr(d.sdnn), "rmssd": iqr(d.rmssd), "delay": iqr(d.delay, "{:.0f}")}


if __name__ == "__main__":
    out = pd.DataFrame({"strict": describe(load_cohort(STRICT)), "less_strict": describe(load_cohort(NOISY))})
    ref = RESULTS / "causal_theory" / "vitaldb_by_window.csv"      # less strict cohort: the NN-edited reference used for scoring
    if ref.exists():
        r = pd.read_csv(ref).drop_duplicates("segment")
        out.loc["sdnn", "less_strict"], out.loc["rmssd", "less_strict"] = iqr(r.ref_sdnn), iqr(r.ref_rmssd)
    (RESULTS / "paper").mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / "paper" / "cohorts.csv")
    print(out.to_string())
