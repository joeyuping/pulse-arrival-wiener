"""Causal theory filter: fixed-lag Kalman filter of the PPG beat-time model with built-in event / rhythm detection.

One pass over the beats, nothing looks further ahead than L beats.

State at beat n (times in ms):
    tau_n                 true (ECG-like) beat time
    x_n, x_{n-1}          true IBI deviation from the level mu, AR(2):  x_n = a1 x_{n-1} + a2 x_{n-2} + w_n,  w ~ N(0, q)
    mu_n                  IBI level, slow random walk (variance q_mu per beat)
    tau_{n-1..n-L-2}      lagged true beat times (fixed-lag smoothing and the posterior HRV terms)
    tau_n = tau_{n-1} + mu + x_n;    PPG beat time y_n = tau_n + e_n,  e ~ N(0, sigma^2)   (jitter)
Parameters (a1, a2, q, sigma^2) come from the trained theory filter's parameter map (TheoryFilter or its torch-free
NumpyTheoryFilter) applied to the six
statistics of the trailing W accepted beats, refreshed every `every` beats; the trailing beats carry over from earlier
runs of the same recording (call reset() between recordings); population default only before the first 30 beats.

Detectors, all computed from quantities the filter produces anyway:
    event (one displaced beat)  an ectopic beat with compensatory pause, or a single large timing glitch, is one beat
            displaced by Delta. Its signature in the innovations is +Delta at beat n and -(T K_n)[0] Delta at beat
            n+1. Generalised likelihood ratio from the two normalised innovations:
                Lambda = (v_n/F_n + s v_{n+1}/F_{n+1})^2 / (1/F_n + s^2/F_{n+1}),  s = -(T K_n)[0]   (~chi2_1 if no event)
            decided at beat n+1 (lag 1): event if Lambda > glr_thr and |Delta| > min_disp x mu. The beat's update is
            then undone (the beat is treated as missing: the filter imputes the sinus timing), and its replacement
            enters the trailing statistics, so events cannot inflate the jitter estimate.
    irregular rhythm            share of event beats among the last `irr_win` beats >= irr_rate, or running mean
            NIS (normalised innovation squared, EWMA over non-event beats) >= nis_thr (nis_mode "abs"; or relative to
            its own trailing median, "rel"). Default "off": absolute NIS is not calibrated outside the training data
            (it flagged 40-95 % of healthy wearable beats); the event-rate trigger alone found irregular VitalDB
            windows with AUC 0.99 and fired on 0 % of resting wearable beats. While irregular, event
            removal is suspended (in AF every beat would be an "event") and the beat is marked.

Output per beat (estimate at lag L): corrected beat time, IBI and successive IBI difference with their posterior
variances; RMSSD^2 = mean(dI_hat^2 + var dI), SDNN^2 = var(I_hat) + mean var I  (the posterior HRV, causal form).
HRV of a model trained with the spectral loss (the default, see ppg2ecg.theory) is computed when a window is
complete: its PPG IBIs, with event beats replaced by the imputed sinus timing, go through the square-root Wiener
filter (model.spectral_ibi), and every index is computed from that HRV beat train. Latency: one window. For a model
trained with the posterior loss, RMSSD / SDNN are the running posterior values above and only the frequency-domain
indices come from the window's spectral train.
"""
from __future__ import annotations

import numpy as np

from .calibrated import descriptors
from .hrv import frequency_metrics, hrv_metrics
from .ibi import clean_ibi, clean_ibi_nan
from .pipeline import WINDOW_S, split_runs, window_ids


class CausalTheoryFilter:
    """Fixed-lag Kalman form of a trained TheoryFilter (see the module docstring). Call reset() between
    recordings; run() once per contiguous run of beats, in time order."""

    def __init__(self, model, lag=3, W=120, every=10, detect=True, glr_thr=25.0, min_disp=0.08,
                 irr_win=30, irr_rate=0.20, nis_thr=4.0, nis_alpha=0.05, q_mu=4.0, sigma_cap=None,
                 nis_mode="off", nis_ref_win=120):
        self.model = model            # TheoryFilter or NumpyTheoryFilter: anything with theta(z)
        self.L, self.W, self.every, self.detect = lag, W, every, detect
        self.glr_thr, self.min_disp = glr_thr, min_disp
        self.irr_win, self.irr_rate, self.nis_thr, self.nis_alpha = irr_win, irr_rate, nis_thr, nis_alpha
        self.q_mu, self.sigma_cap = q_mu, sigma_cap
        self.nis_mode, self.nis_ref_win = nis_mode, nis_ref_win   # "abs", "rel" (vs trailing median NIS), "off"
        self.M = lag + 2
        self.k = 4 + self.M
        self.hist = np.zeros(0)            # accepted IBIs (ms) of earlier runs of the same recording (the past)

    def reset(self):
        self.hist = np.zeros(0)

    def trailing(self, acc_ibi):
        """Trailing W accepted IBIs (earlier runs + this run so far) as beat times in s, or None if < 30."""
        x = np.r_[self.hist, acc_ibi][-self.W:]
        return None if len(x) < 30 else np.r_[0.0, np.cumsum(x)] / 1000.0

    def params(self, t_s):
        # population default (standardised statistics = 0) before 30 beats
        th = self.model.theta(None if t_s is None or len(t_s) < 30 else descriptors(t_s))
        r1, r2 = np.tanh(th[0]), np.tanh(th[1])
        s2 = float(np.exp(th[3]))
        if self.sigma_cap is not None:
            s2 = min(s2, self.sigma_cap ** 2)
        return r1 * (1 - r2), r2, float(np.exp(th[2])), s2

    def system(self, a1, a2, q):
        k = self.k
        T, Q = np.zeros((k, k)), np.zeros((k, k))
        T[0, 0], T[0, 3], T[0, 1], T[0, 2] = 1, 1, a1, a2
        T[1, 1], T[1, 2] = a1, a2
        T[2, 1] = 1
        T[3, 3] = 1
        T[4, 0] = 1
        for j in range(1, self.M):
            T[4 + j, 4 + j - 1] = 1
        Q[:2, :2] = q
        Q[3, 3] = self.q_mu
        return T, Q

    def idx(self, j):
        """State index of tau_{n-j}."""
        return 0 if j == 0 else 4 + j - 1

    def run(self, t_s):
        t_s = np.asarray(t_s, float)
        n = len(t_s)
        y = (t_s - t_s[0]) * 1000.0
        k, L = self.k, self.L
        mu0 = y[1] - y[0]
        a = np.zeros(k)
        a[3] = mu0
        for j in range(self.M):
            a[4 + j] = -(j + 1) * mu0
        P = np.diag([1.0, 400.0, 400.0, 400.0] + [1e4] * self.M)
        acc = y.copy()                                       # PPG times with event beats replaced by imputed ones
        event = np.zeros(n, bool)
        irregular = np.zeros(n, bool)
        glr = np.full(n, np.nan)
        nis = np.full(n, np.nan)
        nis_ewma = 1.0
        a1, a2, q, s2 = self.params(self.trailing(np.zeros(0)))
        T, Q = self.system(a1, a2, q)
        out_I = np.full(n, np.nan); out_vI = np.full(n, np.nan)
        out_dI = np.full(n, np.nan); out_vdI = np.full(n, np.nan); out_tau = np.full(n, np.nan)
        prev = None                                          # (prior a, prior P, v, F, K, T) of beat n-1
        Z0 = np.zeros(k); Z0[0] = 1
        sig2 = np.full(n, s2)
        for i in range(n):
            if i > 0 and i % self.every == 0:
                a1, a2, q, s2 = self.params(self.trailing(np.diff(acc[max(0, i - self.W): i])))
                T, Q = self.system(a1, a2, q)
            sig2[i] = s2
            ap, Pp = (T @ a, T @ P @ T.T + Q) if i > 0 else (a.copy(), P.copy())
            v = y[i] - ap[0]
            F = Pp[0, 0] + s2
            K = Pp[:, 0] / F
            a_new = ap + K * v
            P_new = Pp - np.outer(K, K) * F
            # --- event test for beat i-1, now that beat i's innovation is known
            if self.detect and prev is not None and i >= 6 and not irregular[i - 1]:
                ap1, Pp1, v1, F1, K1, T1 = prev
                s = -(T1 @ K1)[0]
                num = v1 / F1 + s * v / F
                den = 1 / F1 + s * s / F
                lam = num * num / den
                glr[i - 1] = lam
                if lam > self.glr_thr and abs(num / den) > self.min_disp * ap1[3]:
                    event[i - 1] = True
                    acc[i - 1] = ap1[0]                         # imputed sinus timing
                    a_prev, P_prev = ap1, Pp1                   # undo beat i-1's update (treat as missing)
                    ap, Pp = T @ a_prev, T @ P_prev @ T.T + Q
                    v = y[i] - ap[0]
                    F = Pp[0, 0] + s2
                    K = Pp[:, 0] / F
                    a_new = ap + K * v
                    P_new = Pp - np.outer(K, K) * F
            nis[i] = v * v / F
            if not event[i - 1 if i > 0 else 0]:
                nis_ewma = (1 - self.nis_alpha) * nis_ewma + self.nis_alpha * nis[i]
            lo = max(0, i - self.irr_win)
            if self.nis_mode == "abs":
                nis_hi = nis_ewma >= self.nis_thr
            elif self.nis_mode == "rel":            # scale-free: recent NIS vs its own trailing median (x 1/0.455)
                ref = np.nanmedian(nis[max(0, i - self.nis_ref_win): i + 1]) / 0.455 if i >= 20 else np.inf
                nis_hi = nis_ewma >= self.nis_thr * max(ref, 1e-9)
            else:
                nis_hi = False
            if i >= 20 and (event[lo:i].mean() >= self.irr_rate or nis_hi):
                irregular[i] = True
            prev = (ap, Pp, v, F, K, T)
            a, P = a_new, 0.5 * (P_new + P_new.T)
            # --- outputs at lag L (beat m = i - L)
            for j in ([L] if i < n - 1 else range(min(L, i) + 1)):
                m = i - j
                if m < 2:
                    continue
                c1 = np.zeros(k); c1[self.idx(j)] += 1; c1[self.idx(j + 1)] -= 1
                c2 = np.zeros(k); c2[self.idx(j)] += 1; c2[self.idx(j + 1)] -= 2; c2[self.idx(j + 2)] += 1
                out_tau[m] = a[self.idx(j)]
                out_I[m], out_vI[m] = c1 @ a, c1 @ P @ c1
                out_dI[m], out_vdI[m] = c2 @ a, c2 @ P @ c2
        self.hist = np.r_[self.hist, np.diff(acc)][-self.W:]
        return {"y": y, "acc": acc, "tau": out_tau, "I": out_I, "vI": out_vI, "dI": out_dI, "vdI": out_vdI,
                "event": event, "irregular": irregular, "glr": glr, "nis": nis, "sigma2": sig2}


def hrv_from_runs(results, min_beats=20, clean=True):
    """Pooled posterior HRV over runs (dicts from CausalTheory.run); event-adjacent intervals kept (imputed).
    clean: intervals flagged by the IBI artifact cleaner (clean_ibi_nan, causal-free here) are excluded, and so are
    successive differences touching them (as the FFT form's clean_ibi step)."""
    d_all, vd, I_all, vI = [], [], [], []
    for r in results:
        if clean:
            r = dict(r)
            bad = np.zeros(len(r["I"]), bool)
            fin = np.isfinite(r["I"])
            if fin.sum() > 5:
                bad[fin] = ~clean_ibi_nan(r["I"][fin])[1]
            r["I"] = np.where(bad, np.nan, r["I"])
            r["dI"] = np.where(bad | np.r_[False, bad[:-1]], np.nan, r["dI"])
        ok = np.isfinite(r["dI"])
        d_all.append(r["dI"][ok]); vd.append(r["vdI"][ok])
        ok = np.isfinite(r["I"])
        I_all.append(r["I"][ok]); vI.append(r["vI"][ok])
    if not d_all:
        return {"rmssd_ms": np.nan, "sdnn_ms": np.nan, "mean_hr_bpm": np.nan}
    d, v1, I, v2 = map(np.concatenate, (d_all, vd, I_all, vI))
    if len(d) < min_beats:
        return {"rmssd_ms": np.nan, "sdnn_ms": np.nan, "mean_hr_bpm": np.nan}
    return {"rmssd_ms": float(np.sqrt(np.mean(d**2 + v1))), "sdnn_ms": float(np.sqrt(np.var(I, ddof=1) + np.mean(v2))),
            "mean_hr_bpm": float(np.mean(60000.0 / I))}


def causal_hrv(model, ppg_times_s, valid=None, window_s: float = WINDOW_S, min_beats: int = 10, **kwargs) -> dict:
    """Run the causal filter over a recording: split at detection gaps (and at beats with ``valid`` False), cut runs
    into ~``window_s`` windows, filter them in time order with the trailing history carried across.

    ``model``: a TheoryFilter (or a CausalTheoryFilter, then ``kwargs`` are ignored). Returns ``hrv`` (posterior
    RMSSD / SDNN, mean HR) and per beat of the input: ``corrected_time_s`` (lag-L estimate, NaN where not filtered),
    ``ibi_ms`` (interval ending at the beat), ``event`` (displaced / ectopic beat removed), ``irregular`` (irregular
    rhythm mode), plus the per-window filter outputs ``runs``. ``hrv`` also holds the frequency-domain metrics,
    from the square-root Wiener filtered IBIs of each completed window (events imputed), when the model has
    ``spectral_ibi``."""
    ct = model if isinstance(model, CausalTheoryFilter) else CausalTheoryFilter(model, **kwargs)
    ct.reset()
    t = np.asarray(ppg_times_s, float)
    n = len(t)
    run_id = split_runs(t, valid=valid)
    out = {"corrected_time_s": np.full(n, np.nan), "ibi_ms": np.full(n, np.nan),
           "event": np.zeros(n, bool), "irregular": np.zeros(n, bool), "runs": []}
    spec = hasattr(ct.model, "spectral_ibi")
    spec_ibi = np.full(max(n - 1, 0), np.nan)
    for r in np.unique(run_id[run_id >= 0]):
        idx = np.flatnonzero(run_id == r)
        wid = window_ids(t[idx], window_s)
        for w in np.unique(wid):
            ii = idx[wid == w]
            if len(ii) < min_beats:
                continue
            res = ct.run(t[ii])
            out["runs"].append(res)
            out["corrected_time_s"][ii] = t[ii[0]] + res["tau"] / 1000.0
            out["ibi_ms"][ii] = res["I"]
            out["event"][ii] = res["event"]
            out["irregular"][ii] = res["irregular"]
            if spec:
                spec_ibi[ii[:-1]] = clean_ibi(ct.model.spectral_ibi(t[ii[0]] + res["acc"] / 1000.0))
    out["hrv"] = hrv_from_runs(out["runs"]) if out["runs"] else {"rmssd_ms": np.nan, "sdnn_ms": np.nan,
                                                                  "mean_hr_bpm": np.nan}
    if spec and np.isfinite(out["hrv"]["rmssd_ms"]):
        if getattr(ct.model, "loss", "posterior") == "spectral":
            kal = {f"{k}_kalman": out["hrv"][k] for k in ("rmssd_ms", "sdnn_ms")}
            out["hrv"] = {**hrv_metrics(t[1:], spec_ibi), **kal}
        else:
            out["hrv"].update(frequency_metrics(t[1:], spec_ibi))
        out["hrv_ibi_ms"] = spec_ibi
    return out
