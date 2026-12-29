"""Theory filter in the library: training, save/load, posterior HRV through the pipeline, causal form, CLI."""
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ppg2ecg import cli  # noqa: E402
from ppg2ecg.dataset import load_segment  # noqa: E402
from ppg2ecg.hrv import hrv_metrics  # noqa: E402
from ppg2ecg.model import create_model, load_model  # noqa: E402
from ppg2ecg.pipeline import correct_beat_times, process_ppg  # noqa: E402
from ppg2ecg.theory import TheoryFilter  # noqa: E402
from ppg2ecg.theory_causal import CausalTheoryFilter, causal_hrv  # noqa: E402

from .conftest import DATA  # noqa: E402

PRE = Path(__file__).resolve().parents[1] / "pretrained"


@pytest.fixture(scope="module")
def theory(small_table):
    return create_model("theory", epochs=3).fit(small_table)


@pytest.fixture(scope="module")
def seg():
    return load_segment(sorted(DATA.glob("*.npz"))[-1], load_waveforms=True)


def test_save_load_and_dispatch(theory, tmp_path, seg):
    theory.save(tmp_path / "t.pt")
    m2 = load_model(tmp_path / "t.pt")
    assert isinstance(m2, TheoryFilter)
    np.testing.assert_allclose(theory.predict_deviation(seg.ppg_times_s), m2.predict_deviation(seg.ppg_times_s))
    p = theory.params(seg.ppg_times_s)
    assert abs(p["a2"]) < 1 and p["q"] > 0 and p["sigma2"] > 0


def test_spectral_train_hrv_through_pipeline(theory, seg):
    """Default (spectral loss): every HRV index comes from the G^(1/2) beat train, which the result exposes."""
    res = correct_beat_times(theory, seg.ppg_times_s)
    h = res.hrv()
    assert h["hrv_estimator"] == "spectral train" and res.hrv_ibi_ms is not None
    ref = hrv_metrics(seg.ppg_times_s[1:], res.hrv_ibi_ms)
    for k in ("rmssd_ms", "sdnn_ms", "hf_power_ms2", "lf_hf_ratio", "pnn50_pct"):
        assert np.isclose(h[k], ref[k], equal_nan=True), k
    assert "hrv_ibi_ms" in res.beats().columns
    # the MMSE beat times are smoother than the HRV train
    assert h["rmssd_ms"] >= h["rmssd_ms_from_beats"]


def test_posterior_hrv_through_pipeline(small_table, seg):
    theory = create_model("theory", epochs=3, loss="posterior").fit(small_table)
    res = correct_beat_times(theory, seg.ppg_times_s)
    h = res.hrv()
    assert h["hrv_estimator"] == "posterior" and res.posterior is not None
    # the MMSE beat times are smoothed: posterior adds back the variance they lost
    assert h["rmssd_ms"] >= h["rmssd_ms_from_beats"] and h["sdnn_ms"] >= h["sdnn_ms_from_beats"]
    assert 300 < h["mean_ibi_ms"] < 2000
    # non-theory models are unchanged
    rf = create_model("zero")
    assert "hrv_estimator" not in correct_beat_times(rf, seg.ppg_times_s).hrv()


@pytest.mark.parametrize("name", ["theory_vitaldb", "theory_wearable"])
def test_pretrained_close_to_ecg(name, seg):
    path = PRE / f"{name}.pt"
    if not path.exists():
        pytest.skip("pretrained model not present")
    m = load_model(path)
    e = np.diff(seg.ecg_times_s) * 1000
    ref = hrv_metrics(seg.ecg_times_s[1:], e)["rmssd_ms"]
    got = process_ppg(m, seg.ppg, seg.fs).hrv()["rmssd_ms"]
    assert np.isfinite(got) and abs(got - ref) < max(5.0, 0.5 * ref)


def test_causal_runs_and_flags_ectopic_beats(theory, seg):
    t = seg.ppg_times_s.copy()
    out = causal_hrv(theory, t)
    assert np.isfinite(out["hrv"]["rmssd_ms"]) and out["event"].mean() < 0.05
    assert not out["irregular"].any()
    fin = np.isfinite(out["corrected_time_s"])
    assert fin.mean() > 0.9 and np.nanmax(np.abs(out["corrected_time_s"] - t)) < 1.0
    # displace every 25th beat by 30 % of the interval: an ectopic beat with compensatory pause
    mu = np.median(np.diff(t))
    t2 = t.copy()
    ect = np.arange(40, len(t) - 5, 25)
    t2[ect] -= 0.3 * mu
    out2 = causal_hrv(CausalTheoryFilter(theory), t2)
    assert out2["event"][ect].mean() > 0.7
    assert out2["event"][np.setdiff1d(np.arange(len(t)), ect)].mean() < 0.05


def test_cli_train_theory_and_predict_causal(tmp_path):
    model = tmp_path / "theory.pt"
    cli.main(["train", "--model", "theory", "--data", str(DATA), "--limit", "15", "--epochs", "2", "--out", str(model)])
    npz = sorted(DATA.glob("*.npz"))[-2]
    cli.main(["predict", str(npz), "--model", str(model), "--causal", "--out", str(tmp_path / "pred")])
    import json

    import pandas as pd

    h = json.loads((tmp_path / "pred" / "hrv.json").read_text())
    assert h["hrv_estimator"] == "spectral train" and "causal" in h
    b = pd.read_csv(tmp_path / "pred" / "beats.csv")
    assert {"valid", "causal_ibi_ms", "event", "irregular"} <= set(b.columns)


def test_cv_scores_posterior_stage(small_table):
    from ppg2ecg.evaluation import POSTERIOR_STAGE, cross_validate, summarize

    per_case, _ = cross_validate(small_table, {"theory": lambda: create_model("theory", epochs=2)}, n_splits=2,
                                 verbose=False)
    s = summarize(per_case).set_index(["model", "stage"])
    assert ("theory", POSTERIOR_STAGE) in s.index
    beats = s.loc[("theory", "learned_corrected_then_clean")]
    post = s.loc[("theory", POSTERIOR_STAGE)]
    # Every index of the posterior stage comes from the G^(1/2) beat train. G(0) = 1 keeps the mean interval, so mean
    # HR agrees with the MMSE beats up to interval cleaning, which runs on each train separately; RMSSD differs.
    assert abs(post["mean_hr_bpm_mae"] - beats["mean_hr_bpm_mae"]) < 0.05
    assert post["rmssd_ms_mae"] != beats["rmssd_ms_mae"]
