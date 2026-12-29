"""CorrectionResult.neurokit(): the corrected intervals in NeuroKit2's input format, gaps kept as breaks."""
from pathlib import Path

import numpy as np
import pytest

from ppg2ecg.model import load_model
from ppg2ecg.pipeline import correct_beat_times

NPZ = Path(__file__).resolve().parents[1] / "pretrained" / "theory_wearable.npz"
pytestmark = pytest.mark.skipif(not NPZ.exists(), reason="pretrained NumPy theory filter not present")


@pytest.fixture(scope="module")
def res():
    rng = np.random.default_rng(1)
    n = 420
    ibi = 800 + 25 * np.sin(2 * np.pi * 0.25 * np.arange(n) * 0.8) + 10 * rng.standard_normal(n)
    t = np.cumsum(ibi) / 1000.0 + 0.006 * rng.standard_normal(n)       # true beats + arrival jitter
    t = np.r_[t[:200], t[204:]]                                         # four missed beats: a detection gap
    return correct_beat_times(load_model(NPZ), t)


def test_neurokit_matches_reported_hrv(res):
    nk = pytest.importorskip("neurokit2")
    h = nk.hrv_time(res.neurokit()).iloc[0]
    rep = res.hrv()
    assert np.isclose(h["HRV_RMSSD"], rep["rmssd_ms"]) and np.isclose(h["HRV_SDNN"], rep["sdnn_ms"])


def test_neurokit_no_difference_across_gap(res):
    inp = res.neurokit()
    x = res.hrv_ibi_ms
    assert len(inp["RRI"]) == np.isfinite(x).sum()
    # successive in NeuroKit2's sense: stamps differ by the second interval
    succ = np.isclose(np.diff(inp["RRI_Time"]) * 1000.0, inp["RRI"][1:], atol=10)
    assert succ.sum() == np.isfinite(np.diff(x)).sum()


def test_coverage(res):
    assert 0.9 < res.coverage() < 1.0          # the gap and its neighbours are not covered
    assert res.neurokit("beats") is not None and 0.9 < res.coverage("beats") < 1.0
