#!/usr/bin/env python3
"""Per-recording calibrated linear model: deviation_i = w(z) . x_i + b(z).

x_i : centered IBI context of beat i (prev, next, prev2, next2), PPG-only.
z   : recording-level PPG-only descriptors (median IBI, log SD, log RMSSD, lag-1 autocorrelation of IBI and
      of its first difference, log RMSSD/SD). At inference z is computed per ~300 s window.

Ablation, all on the library's case-level 5-fold split:
    L1 global linear + RMSSD-aware loss            (does the loss alone fix ridge?)
    L2 interaction ridge  x (x) [1, z]            (does a slope that varies with z fix it, under squared error?)
    L3 hyper-network z -> (w, b) + RMSSD-aware loss (both)

    python benchmarks/calibrated_linear.py
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ppg2ecg.dataset import build_table, load_cohort
from ppg2ecg.evaluation import case_folds, score_predictions, summarize

OUT = Path(os.environ.get("PPG2ECG_RESULTS", "results/benchmark"))
XCOLS = ["raw_prev_ms_centered", "raw_next_ms_centered", "raw_prev2_ms_centered", "raw_next2_ms_centered"]
ZNAMES = ["median_ibi", "log_sd", "log_rmssd", "ac1_ibi", "ac1_dibi", "log_rmssd_over_sd"]
X_SCALE, DEV_SCALE = 50.0, 20.0


def descriptors(ppg_times_s: np.ndarray) -> np.ndarray:
    ibi = np.diff(np.asarray(ppg_times_s, float)) * 1000.0
    c = ibi - np.median(ibi)
    d = np.diff(ibi)
    sd, rm = np.std(ibi, ddof=1), np.sqrt(np.mean(d**2))
    ac = lambda v: float(np.corrcoef(v[:-1], v[1:])[0, 1]) if len(v) > 3 and np.std(v) > 0 else 0.0  # noqa: E731
    return np.array([np.median(ibi) / 1000.0, np.log(sd), np.log(rm), ac(c), ac(d), np.log(rm / sd)])


def segments(table: pd.DataFrame):
    out = []
    for case, idx in table.groupby("case", sort=False).indices.items():
        g = table.iloc[idx]
        t = g["ppg_time_s"].to_numpy(float)
        out.append({"idx": idx, "x": np.nan_to_num(g[XCOLS].to_numpy(float)) / X_SCALE,
                    "y": g["deviation_ms"].to_numpy(float) / DEV_SCALE, "z": descriptors(t),
                    "ibi": np.r_[0.0, np.diff(t) * 1000.0]})
    return out


# ----------------------------------------------------------------- L2: interaction ridge (closed form)
def interaction_ridge(train, test, alphas=np.logspace(-3, 4, 15)):
    from sklearn.linear_model import RidgeCV

    zmu = np.mean([s["z"] for s in train], 0)
    zsd = np.std([s["z"] for s in train], 0) + 1e-9

    def design(s):
        z = np.r_[1.0, (s["z"] - zmu) / zsd]
        return np.einsum("bi,j->bij", np.c_[s["x"], np.ones(len(s["x"]))], z).reshape(len(s["x"]), -1)

    X = np.vstack([design(s) for s in train])
    y = np.concatenate([s["y"] for s in train])
    m = RidgeCV(alphas=alphas, fit_intercept=False).fit(X, y)
    return [m.predict(design(s)) * DEV_SCALE for s in test], X.shape[1]


# ----------------------------------------------------------------- L1 / L3: torch, RMSSD-aware loss
class Calibrated(nn.Module):
    def __init__(self, nz: int, nx: int, hidden: int = 16, hyper: bool = True):
        super().__init__()
        self.base = nn.Parameter(torch.zeros(nx + 1))
        self.hyper = None
        if hyper:
            self.hyper = nn.Sequential(nn.Linear(nz, hidden), nn.Tanh(), nn.Linear(hidden, nx + 1))
            nn.init.zeros_(self.hyper[-1].weight)
            nn.init.zeros_(self.hyper[-1].bias)

    def forward(self, x, z):  # x (B, T, nx), z (B, nz) -> (B, T)
        w = self.base.expand(len(z), -1) + (self.hyper(z) if self.hyper is not None else 0)
        return (x * w[:, None, :-1]).sum(-1) + w[:, None, -1]


def pad(batch, key, T):
    arr = np.zeros((len(batch), T) + batch[0][key].shape[1:], np.float32)
    for i, s in enumerate(batch):
        arr[i, : len(s[key])] = s[key]
    return torch.from_numpy(arr)


def fit_torch(train, hyper, seed, epochs=150, lr=1e-2, rmssd_weight=2.0, batch=32):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    zmu = np.mean([s["z"] for s in train], 0)
    zsd = np.std([s["z"] for s in train], 0) + 1e-9
    model = Calibrated(len(ZNAMES), len(XCOLS), hyper=hyper)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    huber = nn.HuberLoss(delta=1.0, reduction="none")
    for _ in range(epochs):
        for b0 in range(0, len(train), batch):
            bt = [train[i] for i in rng.permutation(len(train))[b0 : b0 + batch]]
            T = max(len(s["y"]) for s in bt)
            x, y, ibi = pad(bt, "x", T), pad(bt, "y", T), pad(bt, "ibi", T)
            mask = pad([{"m": np.ones(len(s["y"]))} for s in bt], "m", T)
            z = torch.tensor(np.array([(s["z"] - zmu) / zsd for s in bt]), dtype=torch.float32)
            out = model(x, z)
            loss = (huber(out, y) * mask).sum() / mask.sum()
            if rmssd_weight > 0:
                m2 = mask[:, 1:] * mask[:, :-1]
                cor = ibi[:, 1:] - torch.diff(out, dim=1) * DEV_SCALE
                ecg = ibi[:, 1:] - torch.diff(y, dim=1) * DEV_SCALE

                def rmssd(v):
                    dv = torch.diff(v, dim=1) * m2[:, 1:]
                    return torch.sqrt((dv**2).sum(1) / m2[:, 1:].sum(1) + 1e-6)

                loss = loss + rmssd_weight * torch.mean(torch.abs(rmssd(cor) - rmssd(ecg))) / DEV_SCALE
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    def predict(s):
        with torch.no_grad():
            x = torch.from_numpy(s["x"].astype(np.float32))[None]
            z = torch.tensor(((s["z"] - zmu) / zsd)[None], dtype=torch.float32)
            return model(x, z).numpy().ravel() * DEV_SCALE

    predict.model, predict.zmu, predict.zsd = model, zmu, zsd  # for inspecting the learned w(z)
    return predict, n_params


def main():
    torch.set_num_threads(8)
    table = build_table(load_cohort("data/strict_clean427"))
    folds = case_folds(table, 5)
    segs = segments(table)
    seg_fold = np.array([folds[s["idx"][0]] for s in segs])
    specs = {"L2 interaction ridge (squared loss)": ("ridge", None)}
    for seed in (42, 1, 2):
        specs[f"L1 global linear + RMSSD loss s{seed}"] = ("torch", (False, seed))
        specs[f"L3 calibrated linear + RMSSD loss s{seed}"] = ("torch", (True, seed))
    rows, params = [], {}
    for label, (kind, arg) in specs.items():
        t0 = time.time()
        yhat = np.zeros(len(table))
        for k in range(5):
            train = [s for s, f in zip(segs, seg_fold) if f != k]
            test = [s for s, f in zip(segs, seg_fold) if f == k]
            if kind == "ridge":
                preds, params[label] = interaction_ridge(train, test)
            else:
                predict, params[label] = fit_torch(train, *arg)
                preds = [predict(s) for s in test]
            for s, p in zip(test, preds):
                yhat[s["idx"]] = p
        np.save(OUT / "oof" / f"calib_{label.split()[0]}_{label.split()[-1]}.npy", yhat)
        rows += score_predictions(table, yhat, label, folds)
        print(f"  {label:45s} {time.time() - t0:6.1f} s", flush=True)
    s = summarize(pd.DataFrame(rows))
    s = s[s.model != "-"]
    fin = s[s.stage == "learned_corrected_then_adaptive_median3"].set_index("model")
    lrn = s[s.stage == "learned_corrected"].set_index("model")
    out = pd.DataFrame({"params": pd.Series(params), "RMSSD MAE": fin.rmssd_ms_mae, "SDNN MAE": fin.sdnn_ms_mae,
                        "LF/HF MAE": fin.lf_hf_ratio_mae, "beat-time RMSE": lrn.beat_time_rmse_ms,
                        "deviation MAE": lrn.deviation_mae_ms}).loc[list(specs)]
    out.to_csv(OUT / "calibrated_linear.csv")
    pd.set_option("display.width", 200)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
