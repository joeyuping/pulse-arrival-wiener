#!/usr/bin/env python3
"""Strict cohort: HRV from the MMSE beats (G), from the square-root-Wiener beat train (G^1/2), and posterior HRV, vs ECG.
    PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper PYTHONPATH="src;benchmarks" python benchmarks/paper_half_beats.py"""
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from devmodels import NOISY, RESULTS, dev_table
from ppg2ecg.dataset import load_cohort
from ppg2ecg.hrv import hrv_metrics, HRV_METRICS
from ppg2ecg.ibi import clean_ibi
from ppg2ecg.pipeline import posterior_hrv
from ppg2ecg.theory import TheoryFilter
CV = RESULTS / "vitaldb_cv" / "models"
print(HRV_METRICS)
segs = load_cohort(NOISY); fold_of = {}
for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
    fold_of.update({segs[i].subject: k for i in te})
S = dev_table(); S["f"] = S.subject.map(fold_of).fillna(-1).astype(int)
rows = []
for k, te in S.groupby("f"):
    m = TheoryFilter.load(CV / f"{'all' if k < 0 else f'f{k}'}_structured_s42.pt")
    for case, g in te.groupby("case", sort=False):
        e, t = g.ecg_time_s.to_numpy(float), g.ppg_time_s.to_numpy(float)
        ref = hrv_metrics(e[1:], np.diff(e) * 1000)
        cor, _, _ = m.posterior_parts(t)
        out = {"raw PPG": hrv_metrics(t[1:], clean_ibi(np.diff(t) * 1000)),
               "MMSE beats (G)": hrv_metrics(t[1:], clean_ibi(cor)),
               "G^1/2 beats": hrv_metrics(t[1:], clean_ibi(m.spectral_ibi(t))),
               "posterior": posterior_hrv(m, t, np.zeros(len(t), int))}
        for lab, h in out.items():
            rows.append({"case": case, "method": lab, **{q: h.get(q, np.nan) - ref[q] for q in HRV_METRICS if q in ref}})
d = pd.DataFrame(rows)
d.to_csv(RESULTS / "paper" / "half_beats_strict.csv", index=False)
pd.set_option("display.width", 250, "display.float_format", "{:.3f}".format)
cols = [c for c in d.columns if c not in ("case", "method")]
print("MAE"); print(d.groupby("method")[cols].apply(lambda x: x.abs().mean()).T.to_string())
print("median signed"); print(d.groupby("method")[cols].median().T.to_string())
from scipy.stats import wilcoxon
a = d[d.method == "G^1/2 beats"].set_index("case"); b = d[d.method == "posterior"].set_index("case"); c = d[d.method == "MMSE beats (G)"].set_index("case")
for q in ["rmssd_ms", "sdnn_ms", "hf_power_ms2", "lf_hf_ratio"]:
    print(q, "G1/2 vs posterior p=%.3g" % wilcoxon(a[q].abs(), b.loc[a.index, q].abs()).pvalue, " G1/2 vs MMSE p=%.3g" % wilcoxon(a[q].abs(), c.loc[a.index, q].abs()).pvalue)
