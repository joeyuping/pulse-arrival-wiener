#!/usr/bin/env python3
"""Extra models for the size-vs-error plot: ExtraTrees, gradient boosting, kNN and the calibrated linear model.

Scores them with the library pipeline on the standard split and measures deployable sizes.
Run after ``benchmark_models.py compare`` and ``deploy``; then run ``plot_size_vs_error.py``.
Writes results/benchmark/extra_models_summary.csv and extra_model_sizes.csv.
"""
import os, sys, time
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from ppg2ecg.dataset import build_table, load_cohort
from ppg2ecg.evaluation import case_folds, out_of_fold, score_predictions, summarize
from ppg2ecg.features import ALL_FEATURES, FEATURES
from ppg2ecg.model import DeviationModel, create_model

OUT = os.environ.get("PPG2ECG_RESULTS", "results/benchmark")
def custom(est, scaled=False, feats=ALL_FEATURES):
    def f():
        m = DeviationModel("ridge", features=feats)
        steps = [("imputer", SimpleImputer(strategy="median"))] + ([("scaler", StandardScaler())] if scaled else []) + [("model", est)]
        m.estimator = Pipeline(steps); m.name = "custom"
        return m
    return f
specs = {
    "extra_trees_full21": custom(ExtraTreesRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=42)),
    "grad_boost_full21": custom(GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42)),
    "knn25_full21": custom(KNeighborsRegressor(n_neighbors=25, weights="distance", n_jobs=-1), scaled=True),
    "calibrated_linear": lambda: create_model("calibrated", threads=8),
}
size_only = {
    "hgb_core_centered_timefrac5": lambda: DeviationModel("hgb", features=FEATURES),
    "rf100_full21": lambda: DeviationModel("random_forest", features=ALL_FEATURES, n_estimators=100),
}
t = build_table(load_cohort("data/strict_clean427")); folds = case_folds(t, 5)
rows, sizes = [], []
os.makedirs(f"{OUT}/deploy_models", exist_ok=True)
for lab, fac in specs.items():
    p = f"{OUT}/oof/{lab}.npy"
    if os.path.exists(p): y = np.load(p)
    else:
        t0 = time.time(); y = out_of_fold(t, fac, folds); np.save(p, y); print(lab, f"{time.time()-t0:.0f}s", flush=True)
    rows += score_predictions(t, y, lab, folds)
for lab, fac in {**{k: v for k, v in specs.items() if k != "calibrated_linear"}, **size_only}.items():
    m = fac().fit(t); path = f"{OUT}/deploy_models/{lab}.joblib"; m.save(path, compress=3)
    sizes.append({"model": lab, "size_mb_compressed": os.path.getsize(path) / 1e6}); print(sizes[-1], flush=True)
s = summarize(pd.DataFrame(rows)); s.to_csv(f"{OUT}/extra_models_summary.csv", index=False)
pd.DataFrame(sizes).to_csv(f"{OUT}/extra_model_sizes.csv", index=False)
print(s[s.stage.str.contains("learned")][["model","stage","rmssd_ms_mae","beat_time_rmse_ms"]].to_string())
