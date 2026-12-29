"""PPG-only inference: PPG waveform or beat times -> ECG-like beat times, IBIs and HRV.

Waveform input (process_ppg) runs a validity gate first (ppg2ecg.quality): 8 s segments that do not look like a PPG
waveform (pure noise, a loose sensor, a flat or clipped signal) are rejected and their beats are treated like a
detection gap: excluded, and runs are split there. Beat-time input (correct_beat_times) takes an optional
``valid`` mask for the same purpose.

With a theory filter (ppg2ecg.theory.TheoryFilter, any model with ``posterior_parts``) the HRV is the filter's
posterior expectation, computed per window and pooled over windows and runs (CorrectionResult.posterior).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .detection import detect_ppg_peaks
from .hrv import FREQ_METRICS, frequency_metrics, hrv_metrics, neurokit_input
from .ibi import clean_ibi, postprocess_ibi, times_from_ibi
from .quality import ppg_beat_quality

WINDOW_S = 300.0  # the model was trained on 300 s segments
MIN_RUN = 30      # contiguous runs shorter than this are not corrected and excluded from HRV
GAP_HI, GAP_LO = 1.6, 0.5  # an IBI above/below this multiple of the median IBI is a gap (missed/extra beat)


def split_runs(ppg_times_s: np.ndarray, min_run: int = MIN_RUN, gap_hi: float = GAP_HI,
               gap_lo: float = GAP_LO, valid: np.ndarray | None = None) -> np.ndarray:
    """Run id per beat: contiguous stretches without detection gaps, from PPG intervals only.

    A gap is an IBI > ``gap_hi`` x or < ``gap_lo`` x the median IBI (a missed or extra beat). ``valid``
    (optional, per beat): beats marked False (e.g. rejected by the validity gate) belong to no run and split the
    runs around them; the median IBI is taken over intervals between valid beats only.
    Beats in runs shorter than ``min_run`` get run id -1.
    """
    t = np.asarray(ppg_times_s, float)
    run_id = np.full(len(t), -1, dtype=int)
    if len(t) < 2:
        return run_id
    ok = np.ones(len(t), bool) if valid is None else np.asarray(valid, bool)
    ibi = np.diff(t) * 1000.0
    both = ok[1:] & ok[:-1]
    if not both.any():
        return run_id
    med = np.median(ibi[both])
    cut = (ibi > gap_hi * med) | (ibi < gap_lo * med) | ~both
    brk = np.flatnonzero(cut)
    bounds = np.r_[0, brk + 1, len(t)]
    k = 0
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if hi - lo >= min_run and ok[lo:hi].all():
            run_id[lo:hi] = k
            k += 1
    return run_id


@dataclass
class CorrectionResult:
    ppg_times_s: np.ndarray        # input PPG beat times
    deviation_ms: np.ndarray       # predicted dynamic deviation per beat (NaN outside usable runs)
    corrected_times_s: np.ndarray  # after learned correction (raw time outside usable runs)
    final_times_s: np.ndarray      # after correction + post-processing, per run (NaN outside runs)
    final_ibi_ms: np.ndarray       # final_ibi_ms[i] = interval between beats i and i+1; NaN across gaps
    run_id: np.ndarray             # contiguous run per beat, -1 = excluded (run too short, or invalid)
    valid: np.ndarray | None = None        # per beat: passed the waveform validity gate (None: no gate run)
    quality: pd.DataFrame | None = None    # per 8 s segment: gate features and decision (``ok``)
    posterior: dict | None = None          # theory filter: its HRV (see hrv()) pooled over windows
    hrv_ibi_ms: np.ndarray | None = None   # theory filter: the G^(1/2) (HRV) beat train's intervals, NaN across gaps

    def beats(self) -> pd.DataFrame:
        valid = np.ones(len(self.ppg_times_s), bool) if self.valid is None else self.valid
        return pd.DataFrame({
            "ppg_time_s": self.ppg_times_s,
            "valid": valid,
            "run_id": self.run_id,
            "predicted_deviation_ms": self.deviation_ms,
            "corrected_time_s": self.corrected_times_s,
            "final_time_s": self.final_times_s,
            "final_ibi_ms": np.r_[np.nan, self.final_ibi_ms],
            **({} if self.hrv_ibi_ms is None else {"hrv_ibi_ms": np.r_[np.nan, self.hrv_ibi_ms]}),
        })

    def hrv(self) -> dict:
        """HR/HRV from within-run intervals only; no successive difference spans a gap.

        For a theory filter every HRV index comes from its HRV beat train (``hrv_ibi_ms``, the G^(1/2)-filtered
        intervals, ``hrv_estimator`` = "spectral train"); a filter trained with the earlier posterior loss reports
        the posterior RMSSD / SDNN instead (``hrv_estimator`` = "posterior"). The values from the MMSE beat times,
        biased low (RMSSD, HF power) or high (LF/HF), are kept as ``*_from_beats``."""
        h = hrv_metrics(self.ppg_times_s[1:], self.final_ibi_ms)
        if self.posterior is not None:
            return posterior_metrics(h, self.posterior)
        return h

    def _intervals(self, which: str) -> np.ndarray:
        if which == "hrv":
            return self.final_ibi_ms if self.hrv_ibi_ms is None else self.hrv_ibi_ms
        if which == "beats":
            return self.final_ibi_ms
        raise ValueError(f"which must be 'hrv' or 'beats', not {which!r}")

    def neurokit(self, which: str = "hrv") -> dict | None:
        """The intervals in NeuroKit2's input format, ``{"RRI": ms, "RRI_Time": s}``, for any NeuroKit2 HRV function
        (``nk.hrv_time``, ``nk.hrv_frequency``, ``nk.hrv_nonlinear``, ``nk.hrv``)::

            res = correct_beat_times(model, ppg_times_s)
            nk.hrv_time(res.neurokit())

        ``which``: ``"hrv"`` (default) the HRV beat train of a theory filter (the MMSE beat-time intervals for other
        models), the series every reported HRV index is computed from; ``"beats"`` the intervals of the MMSE beat
        times. Intervals outside usable runs are left out, and the time stamps are rebuilt from the intervals within
        each gap-free run, so NeuroKit2 takes no successive difference across a gap. The spectrum interpolates across
        gaps; see :meth:`coverage` for how much of the recording the intervals cover. ``None`` if no interval is usable.

        The HRV beat train has the true spectrum in expectation, which fixes the indices that depend only on the
        interval variances and spectrum (time domain, frequency domain, Poincare SD1 / SD2). Entropy, fractal and
        other nonlinear indices depend on more than that and were not validated against the ECG.
        """
        return neurokit_input(self.ppg_times_s[1:], self._intervals(which))

    def coverage(self, which: str = "hrv") -> float:
        """Fraction of the recording (first to last PPG beat) covered by the intervals of :meth:`neurokit`."""
        x = self._intervals(which)
        span = (self.ppg_times_s[-1] - self.ppg_times_s[0]) * 1000.0 if len(self.ppg_times_s) > 1 else 0.0
        return float(np.nansum(x) / span) if span > 0 else 0.0


def window_ids(ppg_times_s: np.ndarray, window_s: float = WINDOW_S) -> np.ndarray:
    """Window id per beat: the run cut into ~``window_s`` windows of equal duration."""
    t = np.asarray(ppg_times_s, float)
    if len(t) == 0:
        return np.zeros(0, int)
    n_win = max(1, int(round((t[-1] - t[0]) / window_s)))
    edges = np.linspace(t[0], t[-1], n_win + 1)
    return np.clip(np.searchsorted(edges, t, side="right") - 1, 0, n_win - 1)


def predict_deviation_windowed(model, ppg_times_s: np.ndarray, window_s: float = WINDOW_S) -> np.ndarray:
    """Predict deviations in consecutive ~``window_s`` windows (matching the training segment length)."""
    t = np.asarray(ppg_times_s, float)
    win_id = window_ids(t, window_s)
    out = np.zeros(len(t))
    for w in np.unique(win_id):
        m = win_id == w
        if m.sum() >= 3:
            out[m] = model.predict_deviation(t[m])
    return out


def pooled_hrv(ibis, add_d=None, add_v=None, min_ibi: int = 30, min_diff: int = 20) -> dict:
    """RMSSD / SDNN pooled over windows (NaN = excluded interval; no difference spans a window), each window's
    posterior additions weighted by its counts: RMSSD^2 = (sum d^2 + sum n_d add_d) / N_d, SDNN^2 = var + mean add_v."""
    add_d = add_d or [0.0] * len(ibis)
    add_v = add_v or [0.0] * len(ibis)
    v_all, d_all, sd, sv = [], [], 0.0, 0.0
    for x, ad, av in zip(ibis, add_d, add_v):
        x = np.asarray(x, float)
        v = x[np.isfinite(x)]
        d = np.diff(x)
        d = d[np.isfinite(d)]
        v_all.append(v)
        d_all.append(d)
        sd += len(d) * ad
        sv += len(v) * av
    v = np.concatenate(v_all) if v_all else np.zeros(0)
    d = np.concatenate(d_all) if d_all else np.zeros(0)
    if len(v) < min_ibi or len(d) < min_diff:
        return {"rmssd_ms": np.nan, "sdnn_ms": np.nan, "mean_hr_bpm": np.nan}
    return {"rmssd_ms": float(np.sqrt((np.sum(d**2) + sd) / len(d))),
            "sdnn_ms": float(np.sqrt(np.var(v, ddof=1) + sv / len(v))),
            "mean_hr_bpm": float(np.mean(60000.0 / v))}


def posterior_metrics(h: dict, posterior: dict) -> dict:
    """HRV dict ``h`` from corrected beat times -> posterior HRV (RMSSD, SDNN, band powers and ratios)."""
    h = dict(h)
    keys = ["rmssd_ms", "sdnn_ms"] + (FREQ_METRICS if "freq" in posterior else [])
    if "spectral" in posterior:
        keys += [k for k in posterior["spectral"] if k not in keys and k != "mean_ibi_ms"]
    for k in keys:
        h[f"{k}_from_beats"] = h.get(k, np.nan)
    h["rmssd_ms"], h["sdnn_ms"] = posterior["rmssd_ms"], posterior["sdnn_ms"]
    if "freq" in posterior:
        h.update(posterior["freq"])
    if "spectral" in posterior:                              # HRV beat train: every index from it
        h.update({k: v for k, v in posterior["spectral"].items() if k != "mean_ibi_ms"})
    h["hrv_estimator"] = "spectral train" if "spectral" in posterior else "posterior"
    return h


def posterior_hrv(model, ppg_times_s: np.ndarray, run_id: np.ndarray, post: str = "clean",
                  window_s: float = WINDOW_S, min_beats: int = 10) -> dict:
    """Theory-filter posterior HRV over all runs: per ~``window_s`` window (>= ``min_beats`` beats) the corrected
    IBIs (artifact-cleaned unless ``post="none"``) and the variance the smoother removed, pooled. ``freq``: the
    frequency-domain metrics measured on the square-root-Wiener-filtered IBIs (model.spectral_ibi), whose spectrum
    is the posterior estimate of the true one."""
    t = np.asarray(ppg_times_s, float)
    ibis, ad, av = [], [], []
    spec = hasattr(model, "spectral_ibi")
    spec_ibi = np.full(max(len(t) - 1, 0), np.nan)
    for r in np.unique(run_id[run_id >= 0]):
        idx = np.flatnonzero(run_id == r)
        wid = window_ids(t[idx], window_s)
        for w in np.unique(wid):
            ii = idx[wid == w]
            if len(ii) < min_beats:
                continue
            cor, a_d, a_v = model.posterior_parts(t[ii])
            ibis.append(cor if post == "none" else clean_ibi(cor))
            ad.append(a_d)
            av.append(a_v)
            if spec:
                x = model.spectral_ibi(t[ii])
                spec_ibi[ii[:-1]] = x if post == "none" else clean_ibi(x)
    out = pooled_hrv(ibis, ad, av)
    if spec and np.isfinite(out["rmssd_ms"]):
        out["freq"] = frequency_metrics(t[1:], spec_ibi)
        out["ibi"] = spec_ibi
        if getattr(model, "loss", "posterior") == "spectral":
            out["spectral"] = hrv_metrics(t[1:], spec_ibi)
            out["rmssd_ms"], out["sdnn_ms"] = out["spectral"]["rmssd_ms"], out["spectral"]["sdnn_ms"]
    return out


def correct_beat_times(model, ppg_times_s: np.ndarray, post: str = "clean", window_s: float = WINDOW_S,
                       min_run: int = MIN_RUN, smooth: bool | None = None,
                       valid: np.ndarray | None = None) -> CorrectionResult:
    """Split at detection gaps, then per contiguous run: learned correction and IBI post-processing.

    ``valid`` (optional, per beat): beats marked False are excluded and split the runs (see :func:`split_runs`).

    ``post``: ``"clean"`` (artifact cleaning, the default), ``"median3"`` (cleaning + adaptive median-3) or
    ``"none"``. ``smooth`` is the older switch: ``True`` means ``"median3"``, ``False`` means ``"none"``.
    """
    if smooth is not None:
        post = "median3" if smooth else "none"
    t = np.asarray(ppg_times_s, float)
    n = len(t)
    run_id = split_runs(t, min_run, valid=valid)
    dev = np.full(n, np.nan)
    corr_t = t.copy()
    final_t = np.full(n, np.nan)
    final_ibi = np.full(max(n - 1, 0), np.nan)
    for r in np.unique(run_id[run_id >= 0]):
        idx = np.flatnonzero(run_id == r)
        tr = t[idx]
        d = predict_deviation_windowed(model, tr, window_s)
        c = tr - d / 1000.0
        ibi = np.diff(c) * 1000.0
        if len(ibi) >= 3:
            ibi = postprocess_ibi(ibi, post)
        dev[idx], corr_t[idx] = d, c
        final_t[idx] = times_from_ibi(c[0], ibi)
        final_ibi[idx[:-1]] = ibi
    posterior = posterior_hrv(model, t, run_id, post, window_s) if hasattr(model, "posterior_parts") else None
    return CorrectionResult(t, dev, corr_t, final_t, final_ibi, run_id,
                            valid=None if valid is None else np.asarray(valid, bool), posterior=posterior,
                            hrv_ibi_ms=None if posterior is None else posterior.get("ibi"))


def process_ppg(model, ppg: np.ndarray, fs: float, post: str = "clean", polarity: str = "auto",
                smooth: bool | None = None, gate: bool = True, gate_rules: dict | None = None) -> CorrectionResult:
    """Detect systolic peaks in a raw PPG waveform and return ECG-like beat timing.

    ``polarity``: ``"auto"``, ``"as_recorded"`` (systolic peaks up) or ``"inverted"``; see
    :func:`ppg2ecg.detection.detect_ppg_peaks`. ``post`` and ``smooth``: see :func:`correct_beat_times`.
    ``gate`` (default on): run the waveform validity gate first and exclude beats in segments that are not PPG
    (:func:`ppg2ecg.quality.ppg_beat_quality`; ``gate_rules`` overrides its acceptance ranges). A recording
    shorter than one gate segment (8 s) has no valid beats.
    """
    x = np.asarray(ppg, float)
    peaks, pol = detect_ppg_peaks(x, fs, return_polarity=True, polarity=polarity)
    valid = quality = None
    if gate:
        valid, quality = ppg_beat_quality(-x if pol == "inverted" else x, fs, peaks, rules=gate_rules)
    res = correct_beat_times(model, peaks / fs, post=post, smooth=smooth, valid=valid)
    res.quality = quality
    return res
