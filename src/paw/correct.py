"""PPG only -> corrected beat times and HRV."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from .detection import detect_ppg_peaks, fill_nans
from .hrv import hrv_metrics
from .model import PAW
from .quality import ppg_beat_quality
from .shape import LANDMARKS, edit_intervals, polarity, pulse_landmarks, pulse_train

WINDOW_S = 300.0                                                 # the models were trained on five-minute recordings


@dataclass
class Result:
    """One row of :attr:`beats` per pulse that was kept. :attr:`windows`: the filter's own estimate of the jitter (ms) and of
    the jitter-to-HRV ratio rho of every five-minute window."""
    beats: pd.DataFrame            # time_s, deviation_ms, beat_time_s (timing output), hrv_ibi_ms, raw_ibi_ms
    windows: pd.DataFrame
    raw_beats: int
    quality: pd.DataFrame | None = field(default=None, repr=False)

    def hrv(self) -> dict:
        """HR and HRV from the HRV train, by NeuroKit2. No difference spans a gap."""
        return self._metrics("hrv_ibi_ms")

    def prv(self) -> dict:
        """The same from the uncorrected pulses."""
        return self._metrics("raw_ibi_ms")

    def _metrics(self, col):
        x = self.beats[col].to_numpy(float)
        fill = np.nanmedian(x) if np.isfinite(x).any() else 0.0
        return hrv_metrics(np.cumsum(np.where(np.isfinite(x), x, fill)) / 1000, x)

    def coverage(self) -> float:
        """Share of the recording that the corrected intervals cover."""
        t = self.beats.time_s.to_numpy()
        return float(np.nansum(self.beats.hrv_ibi_ms) / 1000 / (t[-1] - t[0])) if len(t) > 1 else 0.0


def _correct(model, t_s, landmarks, valid, window_s, timing_point="peak"):
    n = max(1, int(round((t_s[-1] - t_s[0]) / window_s))) if len(t_s) > 1 else 0
    w = np.clip(np.searchsorted(np.linspace(t_s[0], t_s[-1], n + 1), t_s, side="right") - 1, 0, n - 1) if n else np.zeros(0, int)
    parts, info = [], []
    for k in np.unique(w):
        m = w == k
        p = pulse_train(t_s[m], {a: v[m] for a, v in landmarks.items()}, valid[m], timing_point=timing_point)
        if p is None:
            continue
        o = model.run(p)
        h, raw = (edit_intervals(np.where(p.ok, x, np.nan)) for x in (o.hrv_ibi_ms, np.diff(p.continuous_s) * 1000))
        parts.append(pd.DataFrame({"time_s": p.times_s, "deviation_ms": o.deviation_ms, "beat_time_s": p.times_s - o.deviation_ms / 1000,
                                   "hrv_ibi_ms": np.r_[np.nan, h], "raw_ibi_ms": np.r_[np.nan, raw]}))
        info.append(dict(start_s=p.times_s[0], jitter_ms=np.sqrt(np.median(o.parameters.s2)), rho=o.parameters.rho, usable=p.ok.mean()))
    cols = ["time_s", "deviation_ms", "beat_time_s", "hrv_ibi_ms", "raw_ibi_ms"]
    return Result(pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols, dtype=float), pd.DataFrame(info), len(t_s))


def correct_ppg(model: PAW, ppg, fs: float, ppg_polarity: str = "auto", gate: bool = False, window_s: float = WINDOW_S,
                timing_point: str | None = None) -> Result:
    """Correct a PPG waveform.

    ``ppg_polarity``: "as_recorded" (steep upstroke, systolic peaks up), "inverted", or "auto" (from the skewness of the
    waveform). Set it if you know the sensor: "auto" is wrong for some wrist sensors. ``gate``: also reject pulses in 8-s segments
    that do not look like a PPG (wrist and motion data). Signals below 250 Hz are interpolated first. ``timing_point``:
    "peak", "half", "slope" or "foot"; by default the one that the filter was trained on.
    """
    x = fill_nans(np.asarray(ppg, float))
    if fs < 250:
        up = int(np.ceil(500 / fs))
        x, fs = resample_poly(x, up, 1), fs * up
    pol = polarity(x, fs) if ppg_polarity == "auto" else ppg_polarity
    peaks = detect_ppg_peaks(x, fs, polarity=pol)
    L = pulse_landmarks(x, peaks, fs, pol == "inverted")
    valid, quality = np.isfinite(L["slope"]), None
    if gate:
        v, quality = ppg_beat_quality(-x if pol == "inverted" else x, fs, peaks)
        valid &= np.asarray(v, bool)
    res = _correct(model, peaks / fs, L, valid, window_s, timing_point or model.timing_point)
    res.quality = quality
    return res


def correct_beats(model: PAW, times_s, valid=None, window_s: float = WINDOW_S) -> Result:
    """Correct pulse times when there is no waveform. Needs a filter for pulse times (kind "intervals")."""
    if model.shape:
        raise ValueError("this filter needs the PPG waveform; use pretrained/paw_intervals.npz for pulse times")
    t = np.asarray(times_s, float)
    return _correct(model, t, {k: np.full(len(t), np.nan) for k in LANDMARKS}, np.ones(len(t), bool) if valid is None else np.asarray(valid, bool), window_s)
