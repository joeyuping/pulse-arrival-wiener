#!/usr/bin/env python3
"""Do the learned physical parameters match their ECG-measured counterparts? Strict cohort, held-out fold models
(as paper_strict.py). Learned sigma^2 (jitter variance) vs measured Var(second difference of the delay)/6;
learned true-HRV level (RMSSD of the AR(2) process) vs ECG RMSSD; learned rho vs measured rho.

    PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper PYTHONPATH="src;benchmarks" python benchmarks/paper_param_check.py
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

from devmodels import NOISY, RESULTS, dev_table
from ppg2ecg.dataset import load_cohort
from ppg2ecg.theory import TheoryFilter

CV = RESULTS / "vitaldb_cv" / "models"


def ar2_rmssd(a1, a2, q, n=4096):
    f = np.fft.rfftfreq(n)
    S = q / np.abs(1 - a1 * np.exp(-2j * np.pi * f) - a2 * np.exp(-4j * np.pi * f)) ** 2
    return np.sqrt(2 * np.trapezoid(4 * np.sin(np.pi * f) ** 2 * S, f))


segs = load_cohort(NOISY)
fold_of = {}
for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
    fold_of.update({segs[i].subject: k for i in te})
t = dev_table()
models = {}
rows = []
for case, g in t.groupby("case", sort=False):
    k = fold_of.get(g.subject.iloc[0], -1)
    if k not in models:
        models[k] = TheoryFilter.load(CV / f"{'all' if k < 0 else f'f{k}'}_structured_s42.pt")
    p = models[k].params(g.ppg_time_s.to_numpy())
    tE, tP = g.ecg_time_s.to_numpy() * 1000, g.ppg_time_s.to_numpy() * 1000
    d = tP - tE
    rm_e = np.sqrt(np.mean(np.diff(np.diff(tE)) ** 2))
    s2 = np.var(np.diff(d, 2)) / 6
    rm_l = ar2_rmssd(p["a1"], p["a2"], p["q"])
    rows.append({"case": case, "sigma2_learned": p["sigma2"], "sigma2_measured": s2, "rmssd_learned": rm_l,
                 "rmssd_ecg": rm_e, "rho_learned": 6 * p["sigma2"] / rm_l**2, "rho_measured": 6 * s2 / rm_e**2})
d = pd.DataFrame(rows)
d.to_csv(RESULTS / "paper" / "param_check.csv", index=False)
for a, b in (("sigma2_learned", "sigma2_measured"), ("rmssd_learned", "rmssd_ecg"), ("rho_learned", "rho_measured")):
    r = spearmanr(d[a], d[b])
    print(f"{a:15s} vs {b:16s} Spearman {r.correlation:.2f} (p={r.pvalue:.1g}); medians {d[a].median():.2f} / {d[b].median():.2f}")
