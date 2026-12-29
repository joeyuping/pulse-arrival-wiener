#!/usr/bin/env python3
"""Benchmark models for PPG -> ECG-like beat timing on the strict-clean cohort.

    python benchmarks/benchmark_models.py ablation   # random-forest feature-set ablation
    python benchmarks/benchmark_models.py compare    # all models, full HRV panel + beat timing
    python benchmarks/benchmark_models.py deploy     # model size + single-thread latency

All parts use the same case-level 5-fold split. Out-of-fold predictions are
cached in ``results/benchmark/oof`` so re-running is cheap.
"""
from __future__ import annotations

import argparse
import io
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ppg2ecg.dataset import build_table, load_cohort
from ppg2ecg.evaluation import case_folds, out_of_fold, paired_comparison, score_predictions, summarize
from ppg2ecg.features import ALL_FEATURES, CENTERED_COLS, FEATURES, IBI_COLS, TIME_COLS
from ppg2ecg.model import DeviationModel, create_model

OUT = Path(os.environ.get("PPG2ECG_RESULTS", "results/benchmark"))
FINAL = "learned_corrected_then_adaptive_median3"

_c = lambda names: [f"raw_{n}_ms_centered" for n in names]  # noqa: E731
_r = lambda names: [f"raw_{n}_ms" for n in names]  # noqa: E731
CORE = ["prev", "next", "prev2", "next2"]
FEATURE_SETS = {
    "full21": ALL_FEATURES,
    "no_time18": IBI_COLS + CENTERED_COLS,
    "raw_time12": IBI_COLS + TIME_COLS,
    "centered_time12": CENTERED_COLS + TIME_COLS,
    "core_raw_centered_time11": _r(CORE) + _c(CORE) + TIME_COLS,
    "core_centered_time7": _c(CORE) + TIME_COLS,
    "core_centered_prevlevel_time8": _c(CORE) + ["raw_prev_ms"] + TIME_COLS,
    "core_centered_timefrac5": _c(CORE) + ["time_frac"],
    "prevnext_centered_time5": _c(["prev", "next"]) + TIME_COLS,
    "core_centered4": _c(CORE),
    "trim7_time10": ["raw_next_ms_centered", "raw_next2_ms_centered", "raw_asym_next_minus_prev_ms", "raw_next_ms",
                     "raw_prev_ms", "raw_diff_prev_ms_centered", "raw_prev_ms_centered"] + TIME_COLS,
}

HEADLINE = ["mean_ibi_ms_mae", "mean_hr_bpm_mae", "sdnn_ms_mae", "rmssd_ms_mae", "sdsd_ms_mae", "pnn20_pct_mae",
            "pnn50_pct_mae", "vlf_power_ms2_mae", "lf_power_ms2_mae", "hf_power_ms2_mae", "total_power_ms2_mae",
            "lf_hf_ratio_mae", "lf_norm_pct_mae", "ibi_mae_ms", "ibi_rmse_ms", "beat_time_mae_ms",
            "beat_time_rmse_ms", "beat_time_p95_ms", "deviation_mae_ms", "deviation_rmse_ms"]


def load(data: Path):
    table = build_table(load_cohort(data))
    return table, case_folds(table, 5)


def oof_cached(label, factory, table, folds):
    path = OUT / "oof" / f"{label}.npy"
    if path.exists():
        return np.load(path)
    t0 = time.time()
    yhat = out_of_fold(table, factory, folds)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, yhat)
    print(f"  {label:40s} {time.time() - t0:7.1f} s")
    return yhat


def run(specs: dict, table, folds, tag: str) -> pd.DataFrame:
    rows = []
    for label, factory in specs.items():
        rows += score_predictions(table, oof_cached(label, factory, table, folds), label, folds)
    per_case = pd.DataFrame(rows)
    per_case.to_csv(OUT / f"{tag}_by_case.csv", index=False)
    summary = summarize(per_case)
    summary.to_csv(OUT / f"{tag}_summary.csv", index=False)
    return per_case, summary


def _rf(features, n, leaf):
    m = DeviationModel("random_forest", features=features, n_estimators=n)
    m.estimator.set_params(model__min_samples_leaf=leaf)
    return m


def cmd_ablation(a):
    table, folds = load(a.data)
    specs = {f"rf100_{k}": (lambda f=f: _rf(f, 100, 5)) for k, f in FEATURE_SETS.items()}
    _, s = run(specs, table, folds, "ablation")
    s = s[s.stage == FINAL].assign(n_features=lambda d: d.model.map(lambda m: len(FEATURE_SETS[m[6:]])))
    cols = ["model", "n_features"] + HEADLINE
    s[cols].to_csv(OUT / "ablation_final_stage.csv", index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(s[["model", "n_features", "mean_hr_bpm_mae", "sdnn_ms_mae", "rmssd_ms_mae", "pnn20_pct_mae",
                 "pnn50_pct_mae", "lf_hf_ratio_mae", "ibi_mae_ms", "beat_time_rmse_ms"]].to_string(index=False))


def compare_specs(features):
    return {
        "zero": lambda: create_model("zero"),
        "ridge": lambda: DeviationModel("ridge", features=ALL_FEATURES),
        "hgb_full21": lambda: DeviationModel("hgb", features=ALL_FEATURES),
        f"hgb_{a_name(features)}": lambda: DeviationModel("hgb", features=features),
        "rf200_full21": lambda: _rf(ALL_FEATURES, 200, 5),
        "rf100_full21": lambda: _rf(ALL_FEATURES, 100, 5),
        f"rf100_{a_name(features)}": lambda: _rf(features, 100, 5),
        f"rf50leaf50_{a_name(features)}": lambda: _rf(features, 50, 50),
        f"rf20leaf100_{a_name(features)}": lambda: _rf(features, 20, 100),
        "cnn_rmssdloss": lambda: create_model("cnn"),
    }


def a_name(features):
    return next(k for k, v in FEATURE_SETS.items() if list(v) == list(features))


def cmd_compare(a):
    table, folds = load(a.data)
    per_case, s = run(compare_specs(FEATURE_SETS[a.features]), table, folds, "compare")
    s = s[s.stage.isin([FINAL, "adaptive_median3_only", "raw_ppg"])]
    s[["model", "stage"] + HEADLINE].to_csv(OUT / "compare_final_stage.csv", index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(s[["model", "stage"] + HEADLINE].T.to_string())
    for other in ["hgb_full21", "cnn_rmssdloss"]:
        pc = paired_comparison(per_case, f"rf100_{a.features}", other)
        pc.to_csv(OUT / f"paired_rf100_{a.features}_vs_{other}.csv", index=False)
        with pd.option_context("display.width", 250, "display.float_format", "{:.4g}".format):
            print(pc.to_string(index=False))


def _latency(fn, windows, repeat=3):
    fn(windows[0])  # warm-up
    times = []
    for w in windows:
        t0 = time.perf_counter()
        for _ in range(repeat):
            fn(w)
        times.append((time.perf_counter() - t0) / repeat * 1000.0)
    return float(np.median(times)), float(np.percentile(times, 95))


def cmd_deploy(a):
    """Train each candidate on the full cohort; measure size and single-thread latency per 300 s window."""
    from ppg2ecg.cnn import CNNDeviationModel, OnnxDeviationModel

    table, _ = load(a.data)
    windows = [g["ppg_time_s"].to_numpy(float) for _, g in list(table.groupby("case", sort=False))[: a.n_windows]]
    feats = FEATURE_SETS[a.features]
    specs = {
        "ridge_full21": lambda: DeviationModel("ridge", features=ALL_FEATURES),
        "hgb_full21": lambda: DeviationModel("hgb", features=ALL_FEATURES),
        f"rf100_{a.features}": lambda: _rf(feats, 100, 5),
        f"rf50leaf50_{a.features}": lambda: _rf(feats, 50, 50),
        f"rf20leaf100_{a.features}": lambda: _rf(feats, 20, 100),
        "rf200_full21 (original)": lambda: _rf(ALL_FEATURES, 200, 5),
    }
    rows = []
    tmp = OUT / "deploy_models"
    tmp.mkdir(parents=True, exist_ok=True)
    for label, factory in specs.items():
        m = factory().fit(table)
        if m.estimator is not None and "model__n_jobs" in m.estimator.get_params():
            m.estimator.set_params(model__n_jobs=1)
        raw = len(pickle.dumps(m.estimator, protocol=5))
        path = tmp / f"{label.split()[0]}.joblib"
        m.save(path, compress=3)
        med, p95 = _latency(m.predict_deviation, windows)
        rows.append({"model": label, "params_or_nodes": _n_nodes(m), "size_mb": raw / 1e6,
                     "size_mb_compressed": os.path.getsize(path) / 1e6, "latency_ms_per_300s_window": med,
                     "latency_ms_p95": p95, "runtime": "scikit-learn, 1 thread"})
        print(rows[-1])
    import torch

    torch.set_num_threads(1)
    cnn = CNNDeviationModel().fit(table) if not (tmp / "cnn.pt").exists() else CNNDeviationModel.load(tmp / "cnn.pt")
    cnn.save(tmp / "cnn.pt")
    cnn.export_onnx(tmp / "cnn.onnx")
    n_params = sum(p.numel() for p in cnn.net.parameters())
    med, p95 = _latency(cnn.predict_deviation, windows)
    rows.append({"model": "cnn_rmssdloss", "params_or_nodes": n_params, "size_mb": os.path.getsize(tmp / "cnn.pt") / 1e6,
                 "size_mb_compressed": np.nan, "latency_ms_per_300s_window": med, "latency_ms_p95": p95,
                 "runtime": "PyTorch, 1 thread"})
    onnx_m = OnnxDeviationModel(tmp / "cnn.onnx", threads=1)
    med, p95 = _latency(onnx_m.predict_deviation, windows)
    rows.append({"model": "cnn_rmssdloss (ONNX)", "params_or_nodes": n_params,
                 "size_mb": os.path.getsize(tmp / "cnn.onnx") / 1e6, "size_mb_compressed": np.nan,
                 "latency_ms_per_300s_window": med, "latency_ms_p95": p95, "runtime": "ONNX Runtime, 1 thread"})
    out = pd.DataFrame(rows)
    out["n_beats_per_window_median"] = int(np.median([len(w) for w in windows]))
    out.to_csv(OUT / "deploy_profile.csv", index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(out.to_string(index=False))


def _n_nodes(m) -> int:
    est = m.estimator.named_steps["model"]
    if hasattr(est, "estimators_"):
        return int(sum(t.tree_.node_count for t in est.estimators_))
    if hasattr(est, "_predictors"):
        return int(sum(p[0].nodes.shape[0] for p in est._predictors))
    if hasattr(est, "coef_"):
        return int(np.size(est.coef_) + 1)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["ablation", "compare", "deploy"])
    ap.add_argument("--data", type=Path, default=Path("data/strict_clean427"))
    ap.add_argument("--features", default="core_centered_timefrac5", choices=list(FEATURE_SETS))
    ap.add_argument("--n-windows", type=int, default=100)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"ablation": cmd_ablation, "compare": cmd_compare, "deploy": cmd_deploy}[a.part](a)


if __name__ == "__main__":
    main()
