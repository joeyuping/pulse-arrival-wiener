"""Torch-free theory filter: same results as the torch model, default CLI model, causal form without torch."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ppg2ecg import cli
from ppg2ecg.dataset import load_segment
from ppg2ecg.model import load_model
from ppg2ecg.pipeline import correct_beat_times
from ppg2ecg.theory_causal import causal_hrv
from ppg2ecg.theory_numpy import NumpyTheoryFilter

from .conftest import DATA

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "pretrained"
NPZ = PRE / "theory_wearable.npz"
pytestmark = pytest.mark.skipif(not NPZ.exists(), reason="pretrained NumPy theory filter not present")


@pytest.fixture(scope="module")
def seg():
    return load_segment(sorted(DATA.glob("*.npz"))[-1], load_waveforms=True)


def test_inference_does_not_import_torch():
    code = ("import sys; from ppg2ecg.model import load_model; from ppg2ecg.pipeline import correct_beat_times;"
            "from ppg2ecg.theory_causal import causal_hrv; from ppg2ecg.dataset import load_segment;"
            f"s = load_segment(r'{sorted(DATA.glob('*.npz'))[-1]}'); m = load_model(r'{NPZ}');"
            "correct_beat_times(m, s.ppg_times_s).hrv(); causal_hrv(m, s.ppg_times_s);"
            "assert 'torch' not in sys.modules, 'torch was imported'")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})
    assert r.returncode == 0, r.stderr


def test_matches_torch_model(seg, tmp_path):
    pytest.importorskip("torch")
    for name in ("theory_vitaldb", "theory_wearable"):
        mt, mn = load_model(PRE / f"{name}.pt"), load_model(PRE / f"{name}.npz")
        assert isinstance(mn, NumpyTheoryFilter)
        t = seg.ppg_times_s
        np.testing.assert_allclose(mn.predict_deviation(t), mt.predict_deviation(t), atol=5e-3)
        ht, hn = correct_beat_times(mt, t).hrv(), correct_beat_times(mn, t).hrv()
        assert abs(ht["rmssd_ms"] - hn["rmssd_ms"]) < 1e-3 and abs(ht["sdnn_ms"] - hn["sdnn_ms"]) < 1e-3
        np.testing.assert_allclose(mn.theta(None), mt.theta(None), atol=1e-5)
        assert (causal_hrv(mt, t)["event"] == causal_hrv(mn, t)["event"]).all()
        mt.export_numpy(tmp_path / "x.npz")
        np.testing.assert_allclose(load_model(tmp_path / "x.npz").predict_deviation(t), mn.predict_deviation(t))


def test_default_cli_model_is_numpy_theory(tmp_path):
    npz = sorted(DATA.glob("*.npz"))[-2]
    cli.main(["predict", str(npz), "--causal", "--out", str(tmp_path / "pred")])
    h = json.loads((tmp_path / "pred" / "hrv.json").read_text())
    assert h["hrv_estimator"] in ("spectral train", "posterior") and np.isfinite(h["rmssd_ms"]) and "causal" in h


@pytest.mark.parametrize("name", ["theory_vitaldb", "theory_wearable"])
def test_hrv_beat_train_restores_what_mmse_beats_remove(name):
    """The MMSE beat times pass the PPG intervals through G, the HRV beat train through G^(1/2) >= G. The beats
    therefore lose HF power, inflate LF/HF and underestimate RMSSD relative to the beat train, which restores the
    variability. (Against the ECG the LF/HF sign depends on the population: on these anesthetized windows the
    beat train overestimates HF power slightly, so only the direction relative to the beat train is tested.)"""
    from ppg2ecg.dataset import load_cohort
    from ppg2ecg.hrv import hrv_metrics

    m = load_model(PRE / f"{name}.npz")
    lfhf_gap, rm_beats, rm_post = [], [], []
    for s in load_cohort(DATA, limit=40):
        e = hrv_metrics(s.ecg_times_s[1:], np.diff(s.ecg_times_s) * 1000)
        h = correct_beat_times(m, s.ppg_times_s).hrv()
        assert h["hrv_estimator"] == "spectral train"
        assert h["hf_power_ms2"] >= h["hf_power_ms2_from_beats"]
        lfhf_gap.append(h["lf_hf_ratio_from_beats"] - h["lf_hf_ratio"])
        rm_beats.append(h["rmssd_ms_from_beats"] - e["rmssd_ms"])
        rm_post.append(h["rmssd_ms"] - e["rmssd_ms"])
    assert np.mean(np.asarray(lfhf_gap) > 0) >= 0.9
    assert np.median(rm_post) > np.median(rm_beats)
    if name == "theory_vitaldb":                     # in its training population the MMSE beats are biased low
        assert np.median(rm_beats) < 0 and np.mean(np.asarray(rm_beats) < 0) >= 0.8


def test_causal_frequency_metrics_match_batch_posterior():
    """causal_hrv reports the square-root Wiener spectrum too; on sinus windows it agrees with the batch form."""
    from ppg2ecg.dataset import load_cohort

    m = load_model(PRE / "theory_vitaldb.npz")
    d = []
    for s in load_cohort(DATA, limit=15):
        hb = correct_beat_times(m, s.ppg_times_s).hrv()
        hc = causal_hrv(m, s.ppg_times_s)["hrv"]
        assert np.isfinite(hc["lf_hf_ratio"]) and np.isfinite(hc["hf_power_ms2"])
        d.append(hc["lf_hf_ratio"] - hb["lf_hf_ratio"])
    assert np.median(np.abs(d)) < 0.3


def test_linear_map_default_roundtrip(seg, tmp_path):
    """Default parameter map is linear (40 trainable numbers); torch save/load and NumPy export agree."""
    pytest.importorskip("torch")
    from ppg2ecg.dataset import build_table, load_cohort
    from ppg2ecg.theory import TheoryFilter

    m = TheoryFilter(epochs=2).fit(build_table(load_cohort(DATA)))
    assert m.hidden == 0
    assert sum(p.numel() for n, p in m.net.named_parameters() if n != "log_gamma") == 40
    t = seg.ppg_times_s
    m.save(tmp_path / "lin.pt")
    m2 = load_model(tmp_path / "lin.pt")
    assert m2.hidden == 0
    np.testing.assert_allclose(m2.predict_deviation(t), m.predict_deviation(t), atol=1e-6)
    m.export_numpy(tmp_path / "lin.npz")
    mn = load_model(tmp_path / "lin.npz")
    assert mn.W2 is None
    np.testing.assert_allclose(mn.predict_deviation(t), m.predict_deviation(t), atol=5e-3)
    np.testing.assert_allclose(mn.theta(None), m.theta(None), atol=1e-5)
