#!/usr/bin/env python3
"""Why the six window statistics suffice, and why the parameter map transfers poorly (Supplementary S4).

1. Identity. Under the model the successive differences of the PPG intervals are those of the true intervals plus the
   second difference of white jitter (variance 6 sigma^2, lag-1 autocorrelation -2/3), so
       ac1(dI_P) = (1 - w) r_E - (2/3) w,     w = 6 sigma^2 / RMSSD_P^2 = rho / (1 + rho),
   with r_E the lag-1 autocorrelation of the true differences. The statistic identifies w with leverage r_E + 2/3.
   Checked on every window with paired beats (w from the RMSSD inflation, r_E from the ECG).
2. Learned ratio. The filter depends on (q, sigma^2) only through sigma^2/q. Its learned value per window is compared
   with the window's own value (AR(2) of the ECG intervals by Yule-Walker, sigma^2 from the RMSSD inflation), out of
   sample: VitalDB fold models (patient 5-fold, less strict cohort) on the strict windows, wearable leave-one-subject-
   out models on the wearable runs, and across populations the whole-cohort VitalDB model on the wearable runs and
   the whole-wearable model (pretrained/theory_wearable) on the strict windows.
3. Learned map. For every fold / LOSO model, the slopes of log sigma^2 and log q on the raw statistics (the
   redundant log(RMSSD/SD) folded into log RMSSD and log SD).

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper python benchmarks/paper_identity_check.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from devmodels import NOISY, RESULTS, STRICT
from paper_model_figure import oracle_params
from ppg2ecg.dataset import load_cohort
from ppg2ecg.theory import TheoryFilter
from structured_posterior import CV, OUT as SPO, wearable_records
from train_cnn_on_noisy import noisy_runs_table

ROOT = Path(__file__).resolve().parents[1]
OUT = RESULTS / "paper" / "identity_check"
NAMES = ["median_ibi_s", "log_sd", "log_rmssd", "ac1_ibi", "ac1_dibi"]
MIN_BEATS = 100


def ac1(v):
    v = v - v.mean()
    return float(np.sum(v[:-1] * v[1:]) / np.sum(v * v))


def log_ratio(p):
    return float(np.log(p["sigma2"] / p["q"]))


def window(pop, unit, te, tp, m_in, m_cross):
    ie, ip = np.diff(te) * 1000, np.diff(tp) * 1000
    de, dp = np.diff(ie), np.diff(ip)
    rp, re = np.mean(dp ** 2), np.mean(de ** 2)
    w = (rp - re) / rp
    o = oracle_params(ie, ip)
    r = {"pop": pop, "unit": unit, "ac1_dP": ac1(dp), "r_E": ac1(de), "w": w, "rho": rp / re - 1,
         "pred": (1 - w) * ac1(de) - 2 / 3 * w}
    if o["sigma2"] > 0 and o["q"] > 0:
        r.update(oracle=log_ratio(o), learned_in=log_ratio(m_in.params(tp)), learned_cross=log_ratio(m_cross.params(tp)))
    return r


def slopes(m):
    W = m.net.hyper[0].weight.detach().numpy() / m.net.zs.numpy()
    E = W.copy()
    E[:, 2] += W[:, 5]
    E[:, 1] -= W[:, 5]
    return E[:, :5]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    segs = load_cohort(NOISY)
    fold_of = {}
    for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros(len(segs)), groups=[s.subject for s in segs])):
        fold_of.update({segs[i].subject: k for i in te})
    fold_models = {k: TheoryFilter.load(CV / "models" / f"f{k}_structured_s42.pt") for k in range(5)}
    all_vit = TheoryFilter.load(CV / "models" / "all_structured_s42.pt")
    all_wear = TheoryFilter.load(ROOT / "pretrained" / "theory_wearable.pt")
    rows = []
    for s in load_cohort(STRICT):
        m_in = fold_models.get(fold_of.get(s.subject), all_vit)
        rows.append(window("anesthetized", s.name, np.asarray(s.ecg_times_s), np.asarray(s.ppg_times_s), m_in, all_wear))
    recs = wearable_records()
    loso = {}
    for rec, v in recs.items():
        subj = rec.split("_")[0]
        if subj not in loso:
            loso[subj] = TheoryFilter.load(SPO / "models" / f"loso_wearable_{subj}.pt")
        try:
            tab = noisy_runs_table([v["seg"]])
        except ValueError:
            continue
        for c, g in tab.groupby("case", sort=False):
            if len(g) >= MIN_BEATS:
                rows.append(window(rec.split("_")[1], f"{rec}/{c}", g.ecg_time_s.to_numpy(), g.ppg_time_s.to_numpy(),
                                   loso[subj], all_vit))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "windows.csv", index=False)

    S = []
    for name, m in [*((f"vitaldb_f{k}", fm) for k, fm in fold_models.items()), ("vitaldb_all", all_vit),
                    *((f"wearable_loso_{s}", lm) for s, lm in loso.items()), ("wearable_all", all_wear)]:
        E = slopes(m)
        S.append({"model": name, "family": name.split("_")[0], "q_plus_s2_max": float(np.abs(E[2] + E[3]).max()),
                  **{f"ratio_{n}": 2 * E[3, i] for i, n in enumerate(NAMES)}})
    S = pd.DataFrame(S)
    S.to_csv(OUT / "map_slopes.csv", index=False)
    report(d, S)


def report(d=None, S=None):
    d = pd.read_csv(OUT / "windows.csv") if d is None else d
    S = pd.read_csv(OUT / "map_slopes.csv") if S is None else S
    pd.set_option("display.width", 220, "display.float_format", "{:.2f}".format)
    print("== identity ac1(dI_P) = (1-w) r_E - 2/3 w, by population (medians; correlations across windows)")
    rows = []
    for p, g in d.groupby("pop"):
        rows.append({"pop": p, "n": len(g), "r_E": g.r_E.median(), "leverage": g.r_E.median() + 2 / 3, "w": g.w.median(),
                     "rho": g.rho.median(), "corr_pred_obs": np.corrcoef(g.pred, g.ac1_dP)[0, 1],
                     "mad_pred_obs": np.median(np.abs(g.pred - g.ac1_dP)), "corr_ac1_w": np.corrcoef(g.ac1_dP, g.w)[0, 1]})
    print(pd.DataFrame(rows).set_index("pop").to_string())
    print("\n== learned log(sigma^2/q) vs the window's own value (out of sample)")
    rows = []
    for p, g in d.dropna(subset=["oracle"]).groupby("pop"):
        rows.append({"pop": p, "n": len(g), "own": g.oracle.median(),
                     "in_offset": (g.learned_in - g.oracle).median(), "in_corr": np.corrcoef(g.oracle, g.learned_in)[0, 1],
                     "cross_offset": (g.learned_cross - g.oracle).median(),
                     "cross_corr": np.corrcoef(g.oracle, g.learned_cross)[0, 1]})
    print(pd.DataFrame(rows).set_index("pop").to_string())
    print("\n== slopes of log(sigma^2/q) on the raw statistics (median [min, max] over models); |row q + row s2| max")
    for fam, g in S.groupby("family"):
        cells = ", ".join(f"{n} {g[f'ratio_{n}'].median():+.2f} [{g[f'ratio_{n}'].min():+.2f}, {g[f'ratio_{n}'].max():+.2f}]"
                          for n in NAMES)
        print(f"  {fam} ({len(g)} models): {cells};  max|q+s2| = {g.q_plus_s2_max.max():.1e}")


if __name__ == "__main__":
    main()
