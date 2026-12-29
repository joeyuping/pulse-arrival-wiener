"""Theory filter: the PPG beat-time model, its optimal (MMSE) beat-time correction and posterior HRV.

Model (per ~300 s window of contiguous PPG beats). PPG beat time = true (ECG-like) beat time + jitter:
    I^P_n = I^E_n + d_n - d_{n-1}
    true IBI deviations  x_n = a1 x_{n-1} + a2 x_{n-2} + w_n,  w ~ N(0, q)      S_E(f) = q / |1 - a1 z - a2 z^2|^2
    jitter               d_n white, variance sigma^2                           S_N(f) = 4 sigma^2 sin^2(pi f)
The parameters (a1, a2, log q, log sigma^2, beta) are a linear function of six statistics of the window's PPG
intervals (ppg2ecg.calibrated.descriptors): theta = theta_0 + W z~ + b, 40 trainable numbers (hidden=0, the
default). hidden=H > 0 gives the earlier 6-H-5 tanh hypernetwork (H = 16: 202 numbers); an ablation
(benchmarks/paper_hyper_ablation.py) found it no better within VitalDB and worse on wearable data.

Correction. Corrected IBIs = Wiener filter G = S_E / (S_E + S_N) of the PPG IBIs (the MMSE estimate of the true
IBIs); the delay removed, plus a slow term beta x (9-beat moving average of the IBI level), is the predicted
beat-time deviation (predict_deviation), so the model plugs into ppg2ecg.pipeline like any deviation model.

HRV. The MMSE estimate is smoother than the truth by construction, so HRV from the corrected beat times is biased
low. The filter's HRV is the posterior expectation instead (posterior_parts):
    RMSSD^2 = mean(diff(I_hat)^2) + 2 int |1 - e^{-i 2 pi f}|^2 G S_N df,    SDNN^2 = var(I_hat) + 2 int G S_N df
For the spectrum: E|I_hat(f)|^2 = G^2 P(f) (P = PPG IBI spectrum) is too low wherever G < 1 (HF power low, LF/HF
high). The posterior estimate of the true spectrum is G P: the spectrum of the PPG IBIs filtered by G^(1/2)
(spectral_ibi), so frequency-domain HRV is measured on those. It needs only the gain G and uses the measured P;
adding the model's G S_N to the spectrum of I_hat instead overshot LF and HF on the strict cohort (the AR(2) S_E is
fit for RMSSD, not per band), while the square-root filter was unbiased in every band (median signed error
HF +0.1 ms^2, LF +0.07 ms^2, LF/HF +0.06 vs +1.67 from the beat times).
ppg2ecg.pipeline.correct_beat_times computes it per window and pools over windows and runs
(CorrectionResult.hrv() reports it as rmssd_ms / sdnn_ms when the model is a TheoryFilter).

HRV output (``loss``). "spectral" (default): the model is trained so that the G^(1/2) beat train itself has the
ECG RMSSD, and all HRV (time and frequency domain) is computed with the standard formulas from that one beat train;
the MMSE beat times remain the timing output. "posterior": the earlier form, trained on the posterior RMSSD and
reporting the posterior formulas above for RMSSD / SDNN. On VitalDB and wearable data the two give the same RMSSD
accuracy (benchmarks/paper_half_loss.py); the spectral train serves any downstream HRV software.

Training: Huber loss on the beat-time deviation + 2 x |RMSSD term - ECG RMSSD| / 20, the RMSSD term from the
G^(1/2) train ("spectral") or the posterior formula ("posterior", the "slow_mmse_post" variant of
benchmarks/structured_v2.py, where the model was developed). A causal, beat-by-beat version with built-in
ectopic-beat and irregular-rhythm detection is in ppg2ecg.theory_causal; torch-free inference in
ppg2ecg.theory_numpy (export_numpy).
"""
from __future__ import annotations

import os

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .calibrated import descriptors

MA = 9
KIND = "theory"
_KINDS = (KIND, "structured_v2")      # files saved by benchmarks/structured_v2.py load too


def moving_avg(x, k=MA):
    """Centred moving average with edge renormalisation (torch or numpy)."""
    if isinstance(x, np.ndarray):
        w = np.ones(k)
        return np.convolve(x, w, "same") / np.convolve(np.ones_like(x), w, "same")
    w = torch.ones(1, 1, k) / k
    num = torch.nn.functional.conv1d(x[None, None], w, padding=k // 2)[0, 0]
    den = torch.nn.functional.conv1d(torch.ones_like(x)[None, None], w, padding=k // 2)[0, 0]
    return num / den


class TheoryNet(nn.Module):
    def __init__(self, z_mean, z_std, slow=True, gamma=1.0, hidden=0):
        super().__init__()
        self.hidden = int(hidden)
        self.slow, self.fixed_gamma = slow, gamma
        self.register_buffer("zm", torch.tensor(z_mean, dtype=torch.float32))
        self.register_buffer("zs", torch.tensor(z_std, dtype=torch.float32))
        self.base = nn.Parameter(torch.tensor([0.5, 0.0, np.log(8.0), np.log(20.0), -0.5], dtype=torch.float32))
        self.hyper = (nn.Sequential(nn.Linear(6, 5)) if self.hidden == 0 else
                      nn.Sequential(nn.Linear(6, self.hidden), nn.Tanh(), nn.Linear(self.hidden, 5)))
        nn.init.zeros_(self.hyper[-1].weight)
        nn.init.zeros_(self.hyper[-1].bias)
        self.log_gamma = nn.Parameter(torch.tensor(np.log(0.5), dtype=torch.float32))

    def gamma(self):
        return torch.tensor(float(self.fixed_gamma)) if self.fixed_gamma is not None else torch.exp(self.log_gamma)

    def theta(self, z):
        """Raw parameters (5,) for standardised-inside statistics z (6,)."""
        return self.base + self.hyper((z - self.zm) / self.zs)

    def spectra(self, th, n):
        r1, r2 = torch.tanh(th[0]), torch.tanh(th[1])
        a1, a2 = r1 * (1 - r2), r2
        f = torch.fft.rfftfreq(n)
        zz = torch.exp(-2j * np.pi * f)
        S_E = torch.exp(th[2]) / torch.abs(1 - a1 * zz - a2 * zz**2) ** 2
        S_N = 4 * torch.exp(th[3]) * torch.sin(np.pi * f) ** 2
        return f, zz, S_E, S_N

    def gain(self, th, n):
        """(f, z, G, S_N) with G = S_E / (S_E + S_N) written as 1 / (1 + S_N / S_E), which never forms S_E. The
        direct form is inf/inf at f = 0 when tanh(th[0]) rounds to 1 in float32 (th[0] > ~9, an AR pole on the unit
        circle), which happens for windows far outside the training statistics and turns the model NaN."""
        r1, r2 = torch.tanh(th[0]), torch.tanh(th[1])
        a1, a2 = r1 * (1 - r2), r2
        f = torch.fft.rfftfreq(n)
        zz = torch.exp(-2j * np.pi * f)
        s2 = torch.sin(np.pi * f) ** 2
        S_N = 4 * torch.exp(th[3]) * s2
        G = 1 / (1 + 4 * torch.exp(th[3] - th[2]) * s2 * torch.abs(1 - a1 * zz - a2 * zz**2) ** 2)
        return f, zz, G, S_N

    def forward(self, ibi_c, z, th_fn=None, gamma=None):
        """Centred PPG IBIs (m,) -> (corrected centred IBIs (m,), deviation per beat (m+1,), (f, z, G, S_N)).

        ``th_fn(th, net)`` may replace the parameters (e.g. a measured jitter variance)."""
        th = self.theta(z)
        if th_fn is not None:
            th = th_fn(th, self)
        m = ibi_c.shape[0]
        pad = torch.cat([ibi_c.flip(0), ibi_c, ibi_c.flip(0)])
        f, zz, G, S_N = self.gain(th, 3 * m)
        g = self.gamma() if gamma is None else torch.tensor(float(gamma))
        cor = torch.fft.irfft(torch.fft.rfft(pad) * G ** g, 3 * m)[m: 2 * m]
        dev = torch.cat([torch.zeros(1), torch.cumsum(ibi_c - cor, 0)])        # delay removed by the filter
        if self.slow:
            lvl = moving_avg(ibi_c)
            dev = dev + th[4] * torch.cat([lvl[:1], lvl])
        return cor, dev - dev.mean(), (f, zz, G, S_N)


class TheoryFilter:
    """Theory filter as a deviation model (fit / predict_deviation / save / load) with posterior HRV."""

    name = KIND

    def __init__(self, slow=True, gamma=1.0, rmssd_weight=2.0, seed=42, epochs=60, lr=1e-2, post_loss=True,
                 threads=4, hidden=0, loss="spectral"):
        if loss not in ("spectral", "posterior"):
            raise ValueError(f"loss must be 'spectral' or 'posterior', not {loss!r}")
        self.hidden, self.loss = int(hidden), loss
        self.slow, self.gamma, self.rw, self.seed, self.epochs, self.lr = slow, gamma, rmssd_weight, seed, epochs, lr
        self.post_loss, self.threads = post_loss, threads
        self.net: TheoryNet | None = None

    @staticmethod
    def _prep(t_s):
        t = np.asarray(t_s, float) * 1000
        ibi = np.diff(t)
        return ibi, ibi - ibi.mean(), descriptors(t_s)

    def fit(self, table: pd.DataFrame, fast: bool = True) -> "TheoryFilter":
        """``table``: one row per beat with ``case``, ``ppg_time_s``, ``deviation_ms`` (ppg2ecg.dataset.build_table).

        ``fast=True`` (default) evaluates each minibatch in one vectorised pass (_fit_fast): same model, data order,
        minibatches, loss and optimiser, about 10x faster. ``fast=False`` is the reference per-window loop. Linear maps
        train to the same parameters either way (to ~1e-5); MLP maps are sensitive to float32 rounding and can end in
        a different optimum (as they can between two runs of the loop on different machines or thread counts)."""
        if fast:
            return self._fit_fast(table)
        torch.manual_seed(self.seed)
        torch.set_num_threads(int(os.environ.get("PPG2ECG_TORCH_THREADS", self.threads)))
        segs = []
        for _, g in table.groupby("case", sort=False):
            ibi, c, z = self._prep(g.ppg_time_s.to_numpy())
            y = g.deviation_ms.to_numpy()
            segs.append([torch.tensor(v, dtype=torch.float32) for v in
                         (c, z, ibi - np.diff(y) - ibi.mean(), y - y.mean())])
        Z = np.array([s[1].numpy() for s in segs])
        self.net = TheoryNet(Z.mean(0), Z.std(0) + 1e-9, self.slow, self.gamma, self.hidden)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        huber = nn.HuberLoss(delta=1.0)

        def rm(v):
            return torch.sqrt(torch.mean(torch.diff(v) ** 2) + 1e-6)

        for _ in range(self.epochs):
            for b0 in range(0, len(segs), 16):
                opt.zero_grad()
                loss = 0.0
                idx = range(b0, min(b0 + 16, len(segs)))
                for i in idx:
                    c, z, e, y = segs[i]
                    cor, dev, (f, zz, G, S_N) = self.net(c, z)
                    loss = loss + huber(dev / 20, y / 20)
                    if self.loss == "spectral":
                        half, _, _ = self.net(c, z, gamma=0.5)
                        loss = loss + self.rw * torch.abs(rm(half) - rm(e)) / 20
                    elif self.post_loss:
                        add = 2 * torch.trapezoid(torch.abs(1 - zz) ** 2 * G * S_N, f)
                        post = torch.sqrt(torch.mean(torch.diff(cor) ** 2) + add + 1e-6)
                        loss = loss + self.rw * torch.abs(post - rm(e)) / 20
                    elif self.rw > 0:
                        loss = loss + self.rw * torch.abs(rm(cor) - rm(e)) / 20
                (loss / len(idx)).backward()
                opt.step()
            sched.step()
        self.net.eval()
        return self

    def _loss_terms(self) -> set:
        """RMSSD terms of the training loss (each weighted rmssd_weight, added to the Huber beat-time term):
        "half" RMSSD of the G^(1/2) train, "post" posterior RMSSD, "beats" RMSSD of the MMSE beats."""
        if self.loss == "spectral":
            return {"half"}
        if self.post_loss:
            return {"post"}
        return {"beats"} if self.rw > 0 else set()

    def _fit_fast(self, table: pd.DataFrame) -> "TheoryFilter":
        """fit() with everything that does not depend on the parameters computed once, and every minibatch of 16
        windows evaluated together: parameters, gains and losses as batched tensors, one inverse FFT per window (for
        both gains at once). Matches the per-window loop to float32 rounding."""
        torch.manual_seed(self.seed)
        torch.set_num_threads(int(os.environ.get("PPG2ECG_TORCH_THREADS", self.threads)))
        f32 = torch.float32
        runs = []
        for _, g in table.groupby("case", sort=False):
            ibi, c, z = self._prep(g.ppg_time_s.to_numpy())
            y = g.deviation_ms.to_numpy()
            runs.append((torch.tensor(c, dtype=f32), torch.tensor(z, dtype=f32),
                         torch.tensor(ibi - np.diff(y) - ibi.mean(), dtype=f32), torch.tensor(y - y.mean(), dtype=f32)))
        Z = np.array([r[1].numpy() for r in runs])
        self.net = net = TheoryNet(Z.mean(0), Z.std(0) + 1e-9, self.slow, self.gamma, self.hidden)
        terms = self._loss_terms()

        def rms_diff(v, mask):                       # rm() of each row over its valid entries
            d = torch.diff(v, dim=1) ** 2 * mask[:, 1:]
            return torch.sqrt(d.sum(1) / (mask.sum(1) - 1) + 1e-6)

        batches = []
        with torch.no_grad():
            for b0 in range(0, len(runs), 16):
                rb = runs[b0: b0 + 16]
                ms = [r[0].shape[0] for r in rb]
                spec, seg, s2, zz, zz2, trap = [], [], [], [], [], []
                for i, (c, _, _, _) in enumerate(rb):
                    m = c.shape[0]
                    spec.append(torch.fft.rfft(torch.cat([c.flip(0), c, c.flip(0)])))
                    f = torch.fft.rfftfreq(3 * m)
                    zf = torch.exp(-2j * np.pi * f)
                    seg.append(torch.full((f.shape[0],), i))
                    s2.append(torch.sin(np.pi * f) ** 2)
                    zz.append(zf)
                    zz2.append(zf ** 2)
                    w = torch.full_like(f, float(f[1] - f[0]))          # trapezoid weights on the rfft grid
                    w[0] = w[-1] = w[0] / 2
                    trap.append(w)
                c_pad = torch.nn.utils.rnn.pad_sequence([r[0] for r in rb], batch_first=True)
                mask = torch.nn.utils.rnn.pad_sequence([torch.ones(m) for m in ms], batch_first=True)
                y_pad = torch.nn.utils.rnn.pad_sequence([r[3] for r in rb], batch_first=True)
                ymask = torch.nn.utils.rnn.pad_sequence([torch.ones(m + 1) for m in ms], batch_first=True)
                lvl = [moving_avg(r[0]) for r in rb]
                lvl_pad = torch.nn.utils.rnn.pad_sequence([torch.cat([v[:1], v]) for v in lvl], batch_first=True)
                e_pad = torch.nn.utils.rnn.pad_sequence([r[2] for r in rb], batch_first=True)
                zs = (torch.stack([r[1] for r in rb]) - net.zm) / net.zs
                cat = torch.cat
                batches.append(dict(
                    ms=ms, nf=[s.shape[0] for s in spec], X=cat(spec), seg=cat(seg), s2=cat(s2), zz=cat(zz),
                    zz2=cat(zz2), trap=cat(trap), one_m_zz2=torch.abs(1 - cat(zz)) ** 2, zs=zs, c=c_pad, mask=mask,
                    y=y_pad / 20, ymask=ymask, lvl=lvl_pad, target=rms_diff(e_pad, mask)))

        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        for _ in range(self.epochs):
            for b in batches:
                opt.zero_grad()
                th = net.base + net.hyper(b["zs"])                              # (B, 5)
                r1, r2 = torch.tanh(th[:, 0]), torch.tanh(th[:, 1])
                a1, a2 = (r1 * (1 - r2))[b["seg"]], r2[b["seg"]]
                G = 1 / (1 + 4 * torch.exp(th[:, 3] - th[:, 2])[b["seg"]] * b["s2"]
                         * torch.abs(1 - a1 * b["zz"] - a2 * b["zz2"]) ** 2)
                gains = [G ** net.gamma()] + ([G ** torch.tensor(0.5)] if "half" in terms else [])
                Ys = [torch.split(b["X"] * gg, b["nf"]) for gg in gains]
                outs = [[] for _ in gains]
                for i, m in enumerate(b["ms"]):
                    t = torch.fft.irfft(torch.stack([Y[i] for Y in Ys]), 3 * m)[:, m: 2 * m]
                    for k in range(len(gains)):
                        outs[k].append(t[k])
                cor = torch.nn.utils.rnn.pad_sequence(outs[0], batch_first=True)
                mask, ymask = b["mask"], b["ymask"]
                dev = torch.cat([torch.zeros(cor.shape[0], 1), torch.cumsum((b["c"] - cor) * mask, 1)], 1)
                if self.slow:
                    dev = dev + th[:, 4:5] * b["lvl"]
                dev = (dev - (dev * ymask).sum(1, keepdim=True) / ymask.sum(1, keepdim=True)) * ymask
                a = torch.abs(dev / 20 - b["y"])
                hub = torch.where(a < 1.0, 0.5 * a ** 2, a - 0.5) * ymask            # Huber, delta = 1
                loss = (hub.sum(1) / ymask.sum(1)).sum()
                if "post" in terms:
                    S_N = 4 * torch.exp(th[:, 3])[b["seg"]] * b["s2"]
                    add = torch.zeros(cor.shape[0]).index_add(0, b["seg"], b["trap"] * b["one_m_zz2"] * G * S_N)
                    d2 = (torch.diff(cor, dim=1) ** 2 * mask[:, 1:]).sum(1) / (mask.sum(1) - 1)
                    post = torch.sqrt(d2 + 2 * add + 1e-6)
                    loss = loss + self.rw * torch.abs(post - b["target"]).sum() / 20
                if "half" in terms:
                    half = torch.nn.utils.rnn.pad_sequence(outs[1], batch_first=True)
                    loss = loss + self.rw * torch.abs(rms_diff(half, mask) - b["target"]).sum() / 20
                if "beats" in terms:
                    loss = loss + self.rw * torch.abs(rms_diff(cor, mask) - b["target"]).sum() / 20
                (loss / len(b["ms"])).backward()
                opt.step()
            sched.step()
        net.eval()
        return self

    def save(self, path: str | Path) -> None:
        torch.save({"kind": KIND, "kw": {"slow": self.slow, "gamma": self.gamma, "rmssd_weight": self.rw,
                                         "seed": self.seed, "post_loss": self.post_loss, "hidden": self.hidden, "loss": self.loss},
                    "state_dict": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path) -> "TheoryFilter":
        blob = torch.load(path, map_location="cpu", weights_only=True)
        if blob.get("kind") not in _KINDS:
            raise ValueError(f"{path} is not a theory filter (kind={blob.get('kind')!r})")
        sd = blob["state_dict"]
        kw = dict(blob["kw"])
        kw.setdefault("loss", "posterior")                       # files from before the spectral loss
        kw["hidden"] = int(sd["hyper.2.weight"].shape[1]) if "hyper.2.weight" in sd else 0   # older files: 16
        obj = cls(**kw)
        obj.net = TheoryNet(np.zeros(6), np.ones(6), obj.slow, obj.gamma, obj.hidden)
        obj.net.load_state_dict(blob["state_dict"])
        obj.net.eval()
        return obj

    def _run(self, t_s, th_fn=None, gamma=None):
        ibi, c, z = self._prep(t_s)
        with torch.no_grad():
            cor, dev, ex = self.net(torch.tensor(c, dtype=torch.float32), torch.tensor(z, dtype=torch.float32), th_fn,
                                    gamma)
        return ibi, cor.numpy(), dev.numpy(), ex

    def theta(self, z=None) -> np.ndarray:
        """Raw parameters (5,) for raw statistics ``z`` (6,); ``None``: population default (standardised z = 0)."""
        with torch.no_grad():
            if z is None:
                th = self.net.base + self.net.hyper(torch.zeros(6))
            else:
                th = self.net.theta(torch.tensor(np.asarray(z, float), dtype=torch.float32))
        return th.numpy().astype(float)

    def export_numpy(self, path: str | Path) -> None:
        """Save for torch-free inference (ppg2ecg.theory_numpy.NumpyTheoryFilter; load_model reads .npz)."""
        from .theory_numpy import NumpyTheoryFilter

        NumpyTheoryFilter.from_theory(self).save(path)

    def params(self, t_s) -> dict:
        """Fitted model parameters for one window of PPG beat times: a1, a2, q, sigma2 (ms^2), beta."""
        with torch.no_grad():
            th = self.net.theta(torch.tensor(descriptors(t_s), dtype=torch.float32)).numpy().astype(float)
        r1, r2 = np.tanh(th[0]), np.tanh(th[1])
        return {"a1": r1 * (1 - r2), "a2": r2, "q": float(np.exp(th[2])), "sigma2": float(np.exp(th[3])),
                "beta": float(th[4])}

    def predict_deviation(self, ppg_times_s) -> np.ndarray:
        """Predicted PPG-minus-ECG beat-time deviation (ms) per beat of one window."""
        return self._run(ppg_times_s)[2].astype(float)

    def predict_table(self, table: pd.DataFrame) -> np.ndarray:
        out = np.zeros(len(table))
        t = table.ppg_time_s.to_numpy(float)
        for _, idx in table.groupby("case", sort=False).indices.items():
            out[idx] = self.predict_deviation(t[idx])
        return out

    def posterior_parts(self, ppg_times_s, th_fn=None):
        """(corrected IBIs in ms, MSSD and IBI variance the smoother removed) for one window."""
        ibi, cor, dev, (f, zz, G, S_N) = self._run(ppg_times_s, th_fn)
        f, G, S_N = f.numpy(), G.numpy(), S_N.numpy()
        err = G * S_N                                       # MMSE error spectrum of the IBI estimate (gamma = 1)
        add_d = 2 * np.trapezoid(np.abs(1 - np.exp(-2j * np.pi * f)) ** 2 * err, f)
        add_v = 2 * np.trapezoid(err, f)
        return cor.astype(float) + ibi.mean(), float(add_d), float(add_v)

    def spectral_ibi(self, ppg_times_s, th_fn=None):
        """PPG IBIs (ms) through the square-root Wiener filter G^(1/2): their spectrum is G x PPG spectrum, the
        posterior estimate of the true IBI spectrum. Frequency-domain HRV is measured on these."""
        ibi, half, _, _ = self._run(ppg_times_s, th_fn, gamma=0.5)
        return half.astype(float) + ibi.mean()

    def posterior_hrv(self, ppg_times_s, th_fn=None):
        """(RMSSD, SDNN) in ms for one gap-free window, without artifact cleaning. For whole recordings use
        ppg2ecg.pipeline.correct_beat_times(...).hrv(), which splits at gaps and cleans artifacts."""
        cor, add_d, add_v = self.posterior_parts(ppg_times_s, th_fn)
        return (float(np.sqrt(np.mean(np.diff(cor) ** 2) + add_d)), float(np.sqrt(np.var(cor, ddof=1) + add_v)))
