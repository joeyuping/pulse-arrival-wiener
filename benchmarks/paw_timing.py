"""Size and single-thread latency of PAW (deployment table): NumPy batch, PyTorch batch, causal Kalman form.

One 300 s window of beat times: a strict VitalDB window if the cohort is present (PPG2ECG_STRICT), else a synthetic
beat train with the same length. Baseline models (CNN, calibrated linear, random forest): benchmark_models.py deploy.

    PYTHONPATH="src;benchmarks" python benchmarks/paw_timing.py
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from ppg2ecg import correct_beat_times
from ppg2ecg.model import load_model
from ppg2ecg.theory_causal import CausalTheoryFilter, causal_hrv

PRE = Path(__file__).resolve().parents[1] / "pretrained"
STRICT = Path(os.environ.get("PPG2ECG_STRICT", "data/strict_clean427"))


def beat_times() -> np.ndarray:
    files = sorted(STRICT.glob("*.npz"))
    if files:
        z = np.load(files[0])
        return np.asarray(z["ppg_peak_idx"], float) / float(z["fs"])
    rng = np.random.default_rng(0)
    ibi = 0.6 + 0.02 * np.sin(np.arange(500) * 2 * np.pi * 0.25 * 0.6) + 0.005 * rng.standard_normal(500)
    return np.cumsum(ibi)


def per_call_ms(fn, repeat: int) -> float:
    fn()                                                     # warm-up
    t0 = time.perf_counter()
    for _ in range(repeat):
        fn()
    return (time.perf_counter() - t0) / repeat * 1000.0


def main():
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        torch = None
    t = beat_times()
    print(f"window: {t[-1] - t[0]:.0f} s, {len(t)} beats")
    npz = load_model(PRE / "theory_wearable.npz")
    print(f"PAW .npz on disk: {(PRE / 'theory_wearable.npz').stat().st_size / 1024:.1f} KB")
    # The filter itself, per output: MMSE beat times (predict_deviation) and the HRV beat train (spectral_ibi).
    print(f"NumPy batch:   {per_call_ms(lambda: npz.predict_deviation(t), 500):.2f} ms (MMSE beat times), "
          f"{per_call_ms(lambda: npz.spectral_ibi(t), 500):.2f} ms (HRV beat train) per window")
    if torch is not None:
        pt = load_model(PRE / "theory_wearable.pt")
        print(f"PyTorch batch: {per_call_ms(lambda: pt.predict_deviation(t), 100):.2f} ms (MMSE beat times) per window")
    ms = per_call_ms(lambda: CausalTheoryFilter(npz).run(t), 10)
    print(f"causal Kalman: {ms / len(t) * 1000:.0f} us per beat (with ectopic-beat / irregular-rhythm detection)")
    # End to end, for reference: interval cleaning, filter, and every HRV index (time and frequency domain).
    print(f"end to end:    {per_call_ms(lambda: correct_beat_times(npz, t).hrv(), 50):.1f} ms per window "
          "(correct_beat_times(...).hrv(), NumPy model)")
    print(f"causal, end to end: {per_call_ms(lambda: causal_hrv(npz, t), 5):.0f} ms per window")


if __name__ == "__main__":
    main()
