import json

import numpy as np
import pytest

from paw import PAW, Parameters, correct_beats, correct_ppg
from paw.causal import causal
from paw.cli import main
from paw.model import _innovations, hrv_train, mmse, unusualness


def model_matrices(p, m):
    A = np.eye(m) - np.diag(np.full(m - 1, p.a1), -1) - np.diag(np.full(m - 2, p.a2), -2)
    B = np.linalg.inv(A)
    S = B @ np.diag(_innovations(m, p)) @ B.T
    D = np.diff(np.eye(m + 1), axis=0)
    return S, D @ np.diag(p.s2) @ D.T, D


@pytest.fixture(scope="module")
def case():
    rng, m = np.random.default_rng(0), 150
    p = Parameters(0.5, -0.2, 30.0, np.exp(rng.normal(3, 0.8, m + 1)), np.zeros(m + 1))
    S, N, D = model_matrices(p, m)
    return p, S, N, D, rng.multivariate_normal(np.zeros(m), S + N, 300)


def test_banded_solution_is_the_wiener_estimate(case):
    p, S, N, D, X = case
    x = X[0] - X[0].mean()
    np.testing.assert_allclose(mmse(X[0], p), np.diag(p.s2) @ D.T @ np.linalg.solve(S + N, x), atol=1e-9)


def test_hrv_train_has_the_variability_of_the_heartbeats(case):
    p, S, N, D, X = case

    def r2(c):
        return np.mean([c[i, i] + c[i + 1, i + 1] - 2 * c[i, i + 1] for i in range(len(c) - 1)])

    train = np.mean([np.mean(np.diff(hrv_train(x, p)[0]) ** 2) for x in X])
    best = np.mean([np.mean(np.diff(x - np.diff(mmse(x, p))) ** 2) for x in X])
    assert abs(train / r2(S) - 1) < 0.03 and best < 0.6 * r2(S) and r2(S + N) > 3 * r2(S)


def test_equal_jitter_gives_the_square_root_gain():
    rng, m = np.random.default_rng(1), 200
    p = Parameters(0.5, -0.2, 30.0, np.full(m + 1, 20.0), np.zeros(m + 1))
    S, N, _ = model_matrices(p, m)
    x = rng.multivariate_normal(np.zeros(m), S + N)
    f = np.fft.rfftfreq(m)
    se = 30 / np.abs(1 - 0.5 * np.exp(-2j * np.pi * f) + 0.2 * np.exp(-4j * np.pi * f)) ** 2
    h = np.fft.irfft(np.fft.rfft(x - x.mean()) * np.sqrt(se / (se + 80 * np.sin(np.pi * f) ** 2)), m)
    assert np.corrcoef(h[20:-20], hrv_train(x, p)[0][20:-20])[0, 1] > 0.999


def test_calibrated_power_gives_the_expected_variability(case):
    p, S, N, D, X = case
    g = [hrv_train(x, p, np.ones(len(x), bool))[1] for x in X[:100]]
    assert abs(np.median(g) - 0.5) < 0.06                        # 1/2 when the model holds


def test_unusualness_flags_the_odd_pulse():
    s = np.random.default_rng(3).normal(0, 1, (200, 6))
    s[100] = 15
    u = unusualness(s)
    assert u.shape == (200, 7) and np.argmax(u[:, 0]) == 100


def test_training_learns_and_files_round_trip(tmp_path):
    pytest.importorskip("torch")
    from paw.recording import prepare_recording
    from tests.conftest import make_recording

    data = []
    for k in range(4):
        x = make_recording(jitter_ms=8, seed=k)
        data.append(prepare_recording(x["ecg"], x["ppg"], x["fs"])[0])
    m = PAW("full", epochs=40, batch=2).fit([r.example for r in data])
    m.save(tmp_path / "m.npz")
    o, q = m.run(data[0].train), PAW.load(tmp_path / "m.npz").run(data[0].train)
    np.testing.assert_allclose(o.hrv_ibi_ms, q.hrv_ibi_ms)
    r = data[0]
    true = np.sqrt(np.nanmean(np.diff(r.ecg_ibi_ms) ** 2))
    raw, cor = (np.sqrt(np.mean(np.diff(v) ** 2)) for v in (np.diff(r.train.continuous_s) * 1000, o.hrv_ibi_ms))
    assert abs(cor - true) < 0.4 * abs(raw - true)


PRE = __import__("pathlib").Path(__file__).resolve().parents[1] / "pretrained"


@pytest.mark.skipif(not (PRE / "paw_full.npz").exists(), reason="no pretrained models")
def test_upstroke_filters(rec):
    for kind in ("intervals", "full"):
        m = PAW.load(PRE / f"upstroke_paw_{kind}.npz")
        assert m.timing_point == "slope" and PAW.load(PRE / f"paw_{kind}.npz").timing_point == "peak"
        r, peak = correct_ppg(m, rec["ppg"], rec["fs"]), correct_ppg(m, rec["ppg"], rec["fs"], timing_point="peak")
        assert abs(r.hrv()["mean_hr_bpm"] - 75) < 1 and r.coverage() > 0.95
        assert 0.02 < np.median(peak.beats.time_s.to_numpy() - r.beats.time_s.to_numpy()) < 0.3


def test_pretrained_models_and_command_line(rec, tmp_path):
    r = correct_ppg(PAW.load(PRE / "paw_full.npz"), rec["ppg"], rec["fs"])
    e = np.sqrt(np.mean(np.diff(np.diff(rec["r"]) * 1000) ** 2))
    # the synthetic pulses all have the same clean shape, so the full filter trusts them and should change little, never harm
    assert abs(r.hrv()["rmssd_ms"] - e) < 1.05 * abs(r.prv()["rmssd_ms"] - e) and r.coverage() > 0.9
    m = PAW.load(PRE / "paw_intervals.npz")
    assert abs(correct_beats(m, rec["p"]).hrv()["rmssd_ms"] - e) < abs(r.prv()["rmssd_ms"] - e)
    ibi, d, v = causal(m, rec["p"])
    k = np.isfinite(d)
    assert k.mean() > 0.8 and (v[k] >= 0).all() and np.sqrt(np.mean(d[k] ** 2 + v[k])) < r.prv()["rmssd_ms"]
    np.savez(tmp_path / "x.npz", ppg=rec["ppg"], fs=rec["fs"])
    main(["predict", str(tmp_path / "x.npz"), "--out", str(tmp_path / "o")])
    assert json.loads((tmp_path / "o/hrv.json").read_text())["corrected"]["rmssd_ms"] == pytest.approx(r.hrv()["rmssd_ms"])
