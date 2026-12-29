#!/usr/bin/env python3
"""Score the outputs of Demirel & Holz's code (TBME 2026; github.com/eth-siplab/multimodal-hrv) next to PAW.

Their model outputs one IBI estimate per 2 s step (the mean IBI of an 8 s window); their HRV is the RMSSD / SDNN of
that series ("avg2s", see bidmc_eval.py). Their saved per-subject files (subject_<i>.npz: rr_hat, rr_ecg, mask = the
steps kept by their quality gate) are scored over the first 5 min (steps whose 8 s window ends by 300 s):

    masked     estimate and ECG on the kept steps only (their own convention)
    full_ref   estimate on the kept steps, ECG on all steps (the reference PAW is scored against)

    PYTHONPATH="src;benchmarks" PPG2ECG_RESULTS=results/paper python benchmarks/demirel_holz_score.py bidmc <their_results_dir>
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ppg2ecg.hrv import series_rmssd_sdnn

OUT = Path(os.environ.get("PPG2ECG_RESULTS", "results/benchmark"))


def hrv(x):
    return series_rmssd_sdnn(x)                     # NeuroKit2


def load(res_dir):
    """{subject index: (fold, rr_hat, rr_ecg, keep)} from their per-subject output files."""
    out = {}
    for f in sorted(Path(res_dir).glob("fold_*/ratio_0.80/subject_*.npz")):
        z = np.load(f, allow_pickle=True)
        hat, ecg, keep = (np.asarray(z[k], float) for k in ("rr_hat", "rr_ecg", "mask"))
        out[int(f.stem.split("_")[1])] = (int(f.parts[-3].split("_")[1]), hat, ecg, keep.astype(bool))
    return out


def score_steps(hat, ecg, keep, k0, n):
    """Steps k0 .. k0+n-1 (step k = the 8 s window starting at 2k s)."""
    sl = slice(k0, k0 + n)
    h, e, k = hat[sl], ecg[sl], keep[sl]
    r_hat, s_hat = hrv(h[k])
    r_em, s_em = hrv(e[k])
    r_e, s_e = hrv(e)
    return {"coverage": float(k.mean()) if len(k) else np.nan, "rmssd_avg2s": r_hat, "sdnn_avg2s": s_hat,
            "ecg_masked_rmssd_avg2s": r_em, "ecg_masked_sdnn_avg2s": s_em, "ecg_rmssd_avg2s": r_e,
            "ecg_sdnn_avg2s": s_e, "ibi_mae": float(np.nanmean(np.abs(h[k] - e[k]))) if k.any() else np.nan}


def add_errors(d):
    for m in ("rmssd", "sdnn"):
        d[f"abs_{m}_masked"] = (d[f"{m}_avg2s"] - d[f"ecg_masked_{m}_avg2s"]).abs()
        d[f"abs_{m}_fullref"] = (d[f"{m}_avg2s"] - d[f"ecg_{m}_avg2s"]).abs()
    return d


def mean_median(x):
    return x.mean().round(2).astype(str).add(" (").add(x.median().round(2).astype(str)).add(")")


def main():
    ds, res_dir = sys.argv[1], sys.argv[2]
    if ds == "bidmc":
        names = [f"bidmc{i:02d}" for i in range(1, 54)]
        d = add_errors(pd.DataFrame([{"record": names[i], "fold": fo, **score_steps(h, e, k, 0, 147)}  # 2k + 8 <= 300 s
                                     for i, (fo, h, e, k) in load(res_dir).items()]))
        paw = pd.read_csv(OUT / "bidmc" / "by_window_scored.csv")
        paw = paw[paw.t0 == 0]
        q = paw[paw.method == "uncorrected"].set_index("record")[["reliable", "rhythm"]]
        d = d.join(q, on="record")
        (OUT / "bidmc").mkdir(parents=True, exist_ok=True)
        d.to_csv(OUT / "bidmc" / f"demirel_holz_{Path(res_dir).name}.csv", index=False)
        cols = ["abs_rmssd_masked", "abs_rmssd_fullref", "abs_sdnn_masked", "abs_sdnn_fullref", "ibi_mae", "coverage"]
        pd.set_option("display.width", 220, "display.float_format", "{:.2f}".format)
        for lab, sel in (("all", d.index == d.index), ("reliable", d.reliable >= .95),
                         ("reliable, sinus", (d.reliable >= .95) & (d.rhythm == "sinus"))):
            s = d[sel]
            print(f"\n== Demirel & Holz ({Path(res_dir).name}), BIDMC first 5 min, {lab}: n = {len(s)}; mean (median)")
            print(mean_median(s[cols]).to_string())
            p = paw[paw.record.isin(s.record)].copy()
            p["abs_rmssd_avg2s"] = (p.rmssd_avg2s - p.ecg_rmssd_avg2s).abs()
            p["abs_sdnn_avg2s"] = (p.sdnn_avg2s - p.ecg_sdnn_avg2s).abs()
            g = p.groupby("method")[["abs_rmssd_avg2s", "abs_sdnn_avg2s"]]
            print("  PAW and uncorrected PRV on the same records (full-window ECG reference):")
            print(g.mean().round(2).astype(str).add(" (").add(g.median().round(2).astype(str)).add(")").to_string())
    elif ds == "dalia":
        dalia(res_dir)


def dalia(res_dir):
    """Consecutive 5 min windows over each whole recording, the windows dalia_eval.py scores PAW on (147 steps each).
    Averaged per subject, then over the 15 subjects (their convention); medians over windows in brackets."""
    paw = pd.read_csv(OUT / "dalia" / "by_window.csv")
    paw = paw[paw.minutes == 5]
    for m in ("rmssd", "sdnn"):
        paw[f"abs_{m}_avg2s"] = (paw[f"{m}_avg2s"] - paw[f"ecg_{m}_avg2s"]).abs()
    keys = paw[paw.method == "uncorrected"][["subject", "t0", "pct_edited"]]
    rows = []
    for i, (fo, h, e, k) in load(res_dir).items():
        s = f"S{i + 1}"
        for t0, pe in keys[keys.subject == s][["t0", "pct_edited"]].itertuples(index=False):
            k0 = int(round(t0 / 2))
            if k0 + 147 <= len(h):
                rows.append({"subject": s, "t0": t0, "fold": fo, "pct_edited": pe, **score_steps(h, e, k, k0, 147)})
    d = add_errors(pd.DataFrame(rows))
    (OUT / "dalia").mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "dalia" / f"demirel_holz_{Path(res_dir).name}.csv", index=False)
    cols = ["abs_rmssd_masked", "abs_rmssd_fullref", "abs_sdnn_masked", "abs_sdnn_fullref", "ibi_mae", "coverage"]
    pd.set_option("display.width", 220, "display.float_format", "{:.2f}".format)

    def show(lab, dd, pp):
        print(f"\n== Demirel & Holz ({Path(res_dir).name}), DaLiA 5 min windows, {lab}: {len(dd)} windows, "
              f"{dd.subject.nunique()} subjects; subject mean (window median)")
        sm = dd.groupby("subject")[cols].mean().mean()
        print(sm.round(2).astype(str).add(" (").add(dd[cols].median().round(2).astype(str)).add(")").to_string())
        pc = ["abs_rmssd_avg2s", "abs_sdnn_avg2s", "coverage"]
        g = pp.groupby(["method", "subject"])[pc].mean().groupby("method").mean()
        med = pp.groupby("method")[pc].median()
        print("  PAW / uncorrected PRV on the same windows (full-window ECG reference; their own estimate where present):")
        print(g.round(2).astype(str).add(" (").add(med.round(2).astype(str)).add(")").to_string())

    show("all windows", d, paw.merge(d[["subject", "t0"]]))
    est = paw[(paw.method == "paw_dalia_cv") & paw.rmssd_avg2s.notna()][["subject", "t0"]]
    show("windows where PAW reports an estimate", d.merge(est), paw.merge(est))
    clean = d[d.pct_edited < 5][["subject", "t0"]]
    show("windows with < 5% NN-edited ECG intervals", d.merge(clean), paw.merge(clean))


if __name__ == "__main__":
    main()
