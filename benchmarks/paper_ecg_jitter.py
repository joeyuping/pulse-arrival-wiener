"""Jitter-shaped component of the ECG reference itself: the errors-in-variables AR(2) fit of
paper_jitter_estimators applied to ECG RR intervals instead of PPG intervals.

sigma2_E is the variance of independent beat-time displacements that the fit finds in the ECG beat times
(quantization, R-peak detection, AV conduction, intrinsic sinus-node beat noise all look alike). Reported:
  vitaldb  every window of the strict patients (several per surgery, >= 300 s apart): level, and between- vs
           within-patient spread of log sigma2_E
  strict   integer R peaks vs template-refined (sub-sample) R peaks
  wearable PTT dataset, 500 Hz ECG, integer vs template-refined, by activity
  ppg      strict cohort, same beats: the PPG estimate minus the true jitter (from RMSSD_P^2 - RMSSD_E^2) against the
           ECG estimate, i.e. why PPG-only auto-adaptation overshoots in anesthesia

    python benchmarks/paper_ecg_jitter.py [vitaldb|strict|wearable|ppg|report]
Output: $PPG2ECG_RESULTS/paper/ecg_jitter/{vitaldb,strict,wearable,ppg}.csv
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from paper_ecg_refine import refine
from paper_jitter_estimators import eiv, vitaldb_windows

warnings.filterwarnings("ignore")
RES = Path(os.environ.get("PPG2ECG_RESULTS", "results")) / "paper" / "ecg_jitter"


def row_of(t_s):
    ie = np.diff(np.asarray(t_s, float)) * 1000.0
    re = float(np.mean(np.diff(ie) ** 2))
    s2 = eiv(ie)[3]
    return {"hr": 60000.0 / np.mean(ie), "rmssd2": re, "sigma2_E": s2, "w_E": min(6 * s2 / re, 1.0)}


def run_vitaldb():
    rows = []
    for c, wins in vitaldb_windows().items():
        for s, (te, tp, subj) in wins:
            if len(te) < 100:
                continue
            rows.append({"case": c, "start": s, **row_of(te)})
    return pd.DataFrame(rows)


def run_strict():
    from ppg2ecg.dataset import load_segment
    rows = []
    for p in sorted(Path(os.environ["PPG2ECG_STRICT"]).glob("*.npz")):
        seg = load_segment(p, load_waveforms=True)
        ok, t0, _, tt = refine(seg.ecg, seg.ecg_r_idx)
        r = {"unit": seg.name, "case": seg.name.split("_")[0]}
        for lab, t in (("int", t0), ("tmpl", tt)):
            r.update({f"{k}_{lab}": v for k, v in row_of(t / seg.fs).items()})
        rows.append(r)
    return pd.DataFrame(rows)


def run_wearable():
    import wfdb
    ptt = Path(os.environ["PPG2ECG_PTT"])
    rows = []
    for rec in [ln.strip() for ln in open(ptt / "RECORDS") if ln.strip() and ln.strip() != "s13_walk"]:
        r = wfdb.rdrecord(str(ptt / rec))
        R = np.asarray(wfdb.rdann(str(ptt / rec), "atr").sample, int)
        ecg = r.p_signal[:, r.sig_name.index("ecg")]
        ok, t0, _, tt = refine(ecg, R)
        # longest stretch without missed / extra beats
        ib = np.diff(t0)
        br = np.flatnonzero((ib > 1.4 * np.median(ib)) | (ib < 0.6 * np.median(ib)))
        cuts = np.r_[0, br + 1, len(t0)]
        k = int(np.argmax(np.diff(cuts)))
        sl = slice(cuts[k], cuts[k + 1])
        out = {"rec": rec, "act": rec.split("_")[1], "n": sl.stop - sl.start}
        for lab, t in (("int", t0[sl]), ("tmpl", tt[sl])):
            out.update({f"{k_}_{lab}": v for k_, v in row_of(t / r.fs).items()})
        rows.append(out)
    return pd.DataFrame(rows)


def run_ppg():
    from devmodels import STRICT
    from ppg2ecg.dataset import load_cohort
    rows = []
    for sg in load_cohort(STRICT):
        ie, ip = np.diff(np.asarray(sg.ecg_times_s)) * 1000, np.diff(np.asarray(sg.ppg_times_s)) * 1000
        re, rp = np.mean(np.diff(ie) ** 2), np.mean(np.diff(ip) ** 2)
        rows.append({"unit": sg.name, "rmssd2_E": re, "rmssd2_P": rp, "sigma2_E": eiv(ie)[3], "sigma2_P": eiv(ip)[3],
                     "true_sigma2": (rp - re) / 6})
    return pd.DataFrame(rows)


def report():
    pd.set_option("display.width", 200)
    v = pd.read_csv(RES / "vitaldb.csv")
    v["ls"] = np.log(v.sigma2_E.clip(lower=1e-3))
    multi = v.groupby("case").filter(lambda x: len(x) >= 2)
    within = multi.groupby("case").ls.std().pow(2).mean() ** 0.5
    between = multi.groupby("case").ls.mean().std()
    print(f"VitalDB windows {len(v)} ({v.case.nunique()} patients): sigma2_E median {v.sigma2_E.median():.2f} ms^2 "
          f"(IQR {v.sigma2_E.quantile(.25):.2f}-{v.sigma2_E.quantile(.75):.2f}), share of RMSSD^2 w_E median "
          f"{v.w_E.median():.2f}; log sigma2_E SD within patient {within:.2f}, between patient means {between:.2f}")
    print(f"  corr(log sigma2_E, log RMSSD^2) {np.corrcoef(v.ls, np.log(v.rmssd2))[0, 1]:.2f}; "
          f"corr(log sigma2_E, HR) {np.corrcoef(v.ls, v.hr)[0, 1]:.2f}")
    s = pd.read_csv(RES / "strict.csv")
    print(f"strict ({len(s)}): sigma2_E integer {s.sigma2_E_int.median():.2f}, template-refined "
          f"{s.sigma2_E_tmpl.median():.2f} ms^2 (quantization alone 4/12 = 0.33); w_E {s.w_E_int.median():.2f} -> "
          f"{s.w_E_tmpl.median():.2f}; RMSSD^2 {s.rmssd2_int.median():.2f} -> {s.rmssd2_tmpl.median():.2f}")
    q = RES / "ppg.csv"
    if q.exists():
        q = pd.read_csv(q)
        print(f"strict PPG: eiv {q.sigma2_P.median():.2f}, true {q.true_sigma2.median():.2f}, eiv - true "
              f"{(q.sigma2_P - q.true_sigma2).median():.2f} ms^2 vs ECG eiv {q.sigma2_E.median():.2f}; PPG eiv - ECG eiv "
              f"{(q.sigma2_P - q.sigma2_E).median():.2f}")
    w = pd.read_csv(RES / "wearable.csv")
    print("wearable, by activity (medians):")
    print(w.groupby("act")[["sigma2_E_int", "sigma2_E_tmpl", "w_E_int", "w_E_tmpl", "rmssd2_int", "hr_int"]]
          .median().round(2).to_string())


if __name__ == "__main__":
    RES.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "report"
    if which != "report":
        {"vitaldb": run_vitaldb, "strict": run_strict, "wearable": run_wearable, "ppg": run_ppg}[which]().to_csv(
            RES / f"{which}.csv", index=False)
    report() if which == "report" else None
