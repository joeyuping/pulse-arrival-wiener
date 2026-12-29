#!/usr/bin/env python3
"""External wearable test: PhysioNet Pulse Transit Time PPG dataset (Mehrgardt et al., v1.1.0).

22 healthy adults, sitting / walking / running, finger-clip PPG (MAX30101; distal and proximal phalanx; three
wavelengths) and 3-lead ECG with manually verified R-peak annotations, all at 500 Hz. Models are trained on
VitalDB only (no retraining, no tuning on this dataset).

PPG polarity is fixed to "inverted" for every record from sensor physics (reflectance ADC counts fall as blood
volume rises); ECG is never used to choose it. s13_walk is excluded (the dataset README flags its ECG as noisy).

Two evaluations per record x channel:
  matched  gap-aware, on PPG beats paired with an annotated R peak (same protocol as external_reasonable80.py)
  e2e      end to end, PPG only: all detected PPG peaks -> library pipeline (gap splitting, correction,
           IBI post-processing PPG2ECG_POST)
           -> HRV, against HRV from the annotated ECG R peaks (intervals flagged by the IBI cleaner removed)

    python benchmarks/ptt_external.py --data $PPG2ECG_PTT
"""
from __future__ import annotations

import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from devmodels import POST, RESULTS, SEEDS, dev_models, model_family
from external_reasonable80 import METRICS, evaluate
from ppg2ecg.dataset import Segment
from ppg2ecg.detection import detect_ppg_peaks, match_ppg_to_ecg
from ppg2ecg.hrv import hrv_metrics
from ppg2ecg.ibi import clean_ibi_nan
from ppg2ecg.model import load_model
from ppg2ecg.pipeline import correct_beat_times

OUT = RESULTS / "ptt_external"
CHANNELS = {"pleth_1": "distal, ch1", "pleth_2": "distal, ch2", "pleth_3": "distal, green",
            "pleth_4": "proximal, ch4", "pleth_5": "proximal, ch5", "pleth_6": "proximal, green"}
EXCLUDE = {"s13_walk"}


class Zero:
    def predict_deviation(self, t):
        return np.zeros(len(t))


def e2e_rows(rec, ch, ppg_peaks, r_peaks, fs, models, post=POST):
    ecg_ibi = np.diff(r_peaks / fs) * 1000.0
    ecg_ibi = clean_ibi_nan(ecg_ibi)[0]                       # NaN = flagged; breaks successive differences
    ref = hrv_metrics(r_peaks[1:] / fs, ecg_ibi, frequency=False)
    stages = {"raw_ppg": (Zero(), "none"), "clean_only": (Zero(), "clean"), "median3_only": (Zero(), "median3")}
    stages |= {name: (m, post) for name, m in models.items()}
    rows = []
    for stage, (m, pp) in stages.items():
        res = correct_beat_times(m, ppg_peaks / fs, post=pp)
        got = res.hrv()
        row = {"record": rec, "channel": ch, "stage": stage, "eval": "e2e",
               "ppg_beats_in_runs": float(np.mean(res.run_id >= 0)), "n_ppg_peaks": len(ppg_peaks),
               "n_r_peaks": len(r_peaks)}
        for k in METRICS:
            ok = np.isfinite(got[k]) and np.isfinite(ref[k])
            row[f"abs_err_{k}"] = abs(got[k] - ref[k]) if ok else np.nan
            row[f"err_{k}"] = got[k] - ref[k] if ok else np.nan          # signed: < 0 = variability underestimated
            row[f"ecg_{k}"] = ref[k]
        rows.append(row)
    return rows


def main():
    import wfdb

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("PPG2ECG_PTT", "data/pulse_transit_time_ppg")))
    ap.add_argument("--limit", type=int, default=None, help="first N records only (smoke test)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    models = dev_models()
    for s in SEEDS:                                          # strict + less strict CNN, from train_cnn_on_noisy.py
        f = RESULTS / "dev_models" / f"mixed_cnn_s{s}.pt"
        if f.exists():
            models[f"cnn_strict_plus_noisy_s{s}"] = load_model(f)

    records = [r for r in (a.data / "RECORDS").read_text().split() if r not in EXCLUDE][: a.limit]
    rows = []
    for rec in records:
        r = wfdb.rdrecord(str(a.data / rec))
        fs = float(r.fs)
        R = np.asarray(wfdb.rdann(str(a.data / rec), "atr").sample, int)
        for ch in CHANNELS:
            x = r.p_signal[:, r.sig_name.index(ch)]
            peaks = detect_ppg_peaks(x, fs, polarity="inverted")
            if len(peaks) < 60:
                continue
            pairs = match_ppg_to_ecg(R, peaks, fs)
            seg = Segment(name=f"{rec}_{ch}", fs=fs, ecg_r_idx=pairs[:, 0], ppg_peak_idx=pairs[:, 1])
            for row in evaluate(seg, models):
                rows.append({**row, "record": rec, "channel": ch, "eval": "matched",
                             "match_rate": len(pairs) / len(R)})
            rows += e2e_rows(rec, ch, peaks, R, fs, models)
        print(f"  {rec}", flush=True)

    d = pd.DataFrame(rows)
    d["model"] = d.stage.map(model_family)
    d["post"] = POST
    d["activity"] = d.record.str.split("_").str[1]
    d.to_csv(OUT / "by_record.csv", index=False)
    order = ["raw_ppg", "clean_only", "median3_only", "random_forest", "cnn", "calibrated", "cnn_strict_plus_noisy"]
    cols = [f"abs_err_{m}" for m in METRICS]
    pd.set_option("display.width", 220)
    for ev in ("matched", "e2e"):
        sub = d[(d["eval"] == ev) & (d.channel == "pleth_2")]
        s = sub.groupby(["activity", "model"])[cols].median().unstack("activity")
        s = s.reindex([o for o in order if o in sub.model.unique()])
        s.to_csv(OUT / f"summary_{ev}_pleth2_median.csv")
        print(f"\n{ev}: primary channel pleth_2, median absolute error by activity")
        print(s.round(2).to_string())
    allch = d[d["eval"] == "e2e"].groupby(["channel", "model"]).abs_err_rmssd_ms.median().unstack()
    allch = allch[[o for o in order if o in allch.columns]]
    allch.to_csv(OUT / "summary_e2e_rmssd_by_channel_median.csv")
    print("\ne2e RMSSD median abs error by channel (all activities):")
    print(allch.round(2).to_string())


if __name__ == "__main__":
    main()
