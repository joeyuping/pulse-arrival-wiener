"""Shared settings for the external benchmarks: development cohort, post-processing and trained models.

Environment variables (all optional):
    PPG2ECG_ONE_PER_SUBJECT=1   development cohort = one window per patient (412 instead of 427)
    PPG2ECG_RESULTS=<dir>       where results and cached models go (default results/benchmark)
    PPG2ECG_POST=<mode>         IBI post-processing after correction: clean (default), median3 or none
    PPG2ECG_STRICT=<dir>        strict cohort (default data/strict_clean427; built by `ppg2ecg gather`)
    PPG2ECG_LESS_STRICT=<dir>   less strict cohort (default data/less_strict; built by cohorts/build_less_strict.py)
    PPG2ECG_PTT=<dir>           PhysioNet Pulse Transit Time PPG dataset (default data/pulse_transit_time_ppg)
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from ppg2ecg.calibrated import CalibratedLinearModel
from ppg2ecg.cnn import CNNDeviationModel
from ppg2ecg.dataset import build_table, load_cohort
from ppg2ecg.model import DeviationModel, load_model

RESULTS = Path(os.environ.get("PPG2ECG_RESULTS", "results/benchmark"))
POST = os.environ.get("PPG2ECG_POST", "clean")
SEEDS = (42, 1, 2)
STRICT = Path(os.environ.get("PPG2ECG_STRICT", "data/strict_clean427"))
NOISY = Path(os.environ.get("PPG2ECG_LESS_STRICT", "data/less_strict"))


def dev_table() -> pd.DataFrame:
    """Per-beat table of the strict development cohort (honours PPG2ECG_ONE_PER_SUBJECT)."""
    return build_table(load_cohort(STRICT))


def _cached(path: Path, fit):
    if path.exists():
        return load_model(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = fit()
    m.save(path)
    return m


def dev_models(table: pd.DataFrame | None = None, seeds=SEEDS, tag: str = "strict", extra: pd.DataFrame | None = None,
               kinds=("random_forest", "cnn", "calibrated")) -> dict:
    """Models trained on the development cohort (plus ``extra`` rows if given), cached under RESULTS/dev_models.

    Keys: ``random_forest`` (deterministic), ``cnn_s<seed>`` and ``calibrated_s<seed>``; prefixed with ``tag``
    unless it is ``strict``.
    """
    table = dev_table() if table is None else table
    if extra is not None:
        table = pd.concat([table[extra.columns.intersection(table.columns)], extra], ignore_index=True)
    d = RESULTS / "dev_models"
    pre = "" if tag == "strict" else f"{tag}_"
    out = {}
    if "random_forest" in kinds:
        out[f"{pre}random_forest"] = _cached(d / f"{pre}random_forest.joblib",
                                             lambda: DeviationModel("random_forest", n_estimators=100).fit(table))
    for s in seeds:
        if "cnn" in kinds:
            out[f"{pre}cnn_s{s}"] = _cached(d / f"{pre}cnn_s{s}.pt", lambda: CNNDeviationModel(seed=s, threads=8).fit(table))
        if "calibrated" in kinds:
            out[f"{pre}calibrated_s{s}"] = _cached(d / f"{pre}calibrated_s{s}.pt",
                                                   lambda: CalibratedLinearModel(seed=s, threads=8).fit(table))
    return out


def fold_models(table: pd.DataFrame, folds, k: int, tag: str = "fs500", seed: int = 42,
                kinds=("random_forest", "cnn", "calibrated")) -> dict:
    """Models trained on every fold except ``k`` (one seed), cached under RESULTS/fold_models/<tag>."""
    tr = table[folds != k]
    d = RESULTS / "fold_models" / tag
    fits = {"random_forest": (".joblib", lambda: DeviationModel("random_forest", n_estimators=100).fit(tr)),
            "cnn": (".pt", lambda: CNNDeviationModel(seed=seed, threads=8).fit(tr)),
            "calibrated": (".pt", lambda: CalibratedLinearModel(seed=seed, threads=8).fit(tr))}
    return {kind: _cached(d / f"{kind}_f{k}{fits[kind][0]}", fits[kind][1]) for kind in kinds}


def model_family(name: str) -> str:
    """'cnn_s42' -> 'cnn'; seed suffixes are averaged in reports."""
    return name.rsplit("_s", 1)[0] if name.rsplit("_s", 1)[-1].isdigit() else name
