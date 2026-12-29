"""Feature-free adaptive linear model: the per-recording weights come from a learned encoder of the IBI sequence
instead of six handcrafted recording statistics.

    deviation_i = w(e) . x_i + b(e),   e = [masked mean, masked SD over beats of Enc(c)], median IBI

- ``x_i``: the same four centred neighbouring IBIs as the calibrated model (a 5-tap linear filter of the IBIs).
- ``c``: the recording's centred IBI sequence / 50 ms (the CNN's input).
- ``Enc``: two small dilated Conv1d + tanh layers (8 channels); pooled over the recording, so ``w`` depends on the
  recording as a whole, never on the beat.
- ``w(e) = w0 + MLP(e)``. About 750 parameters. Same Huber + RMSSD-aware loss as the calibrated model.

No labels are used to set ``w``: it is unsupervised per-recording adaptation, not calibration.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ppg2ecg.calibrated import DEV_SCALE, X_SCALE, beat_inputs
from ppg2ecg.cnn import ibi_input


def _torch():
    import torch
    from torch import nn

    return torch, nn


def build_network(channels: int = 8, hidden: int = 16):
    torch, nn = _torch()

    class LearnedAdaptiveLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(nn.Conv1d(1, channels, 5, padding=2), nn.Tanh(),
                                     nn.Conv1d(channels, channels, 5, padding=4, dilation=2), nn.Tanh())
            self.base = nn.Parameter(torch.zeros(5))
            self.hyper = nn.Sequential(nn.Linear(2 * channels + 1, hidden), nn.Tanh(), nn.Linear(hidden, 5))
            nn.init.zeros_(self.hyper[-1].weight)
            nn.init.zeros_(self.hyper[-1].bias)

        def weights(self, c, mask, med):           # c (B, T), mask (B, T), med (B,) seconds
            h = self.enc(c[:, None])                # (B, C, T)
            m = mask[:, None]
            n = m.sum(-1).clamp(min=1)
            mu = (h * m).sum(-1) / n
            sd = torch.sqrt(((h - mu[..., None]) ** 2 * m).sum(-1) / n + 1e-6)
            return self.base + self.hyper(torch.cat([mu, sd, med[:, None] - 0.8], -1))

        def forward(self, x, c, mask, med):
            w = self.weights(c, mask, med)
            return (x * w[:, None, :4]).sum(-1) + w[:, None, 4]

    return LearnedAdaptiveLinear()


def _inputs(t: np.ndarray) -> dict:
    t = np.asarray(t, float)
    return {"x": beat_inputs(t).astype(np.float32), "c": ibi_input(t).astype(np.float32),
            "med": np.float32(np.median(np.diff(t))) if len(t) > 1 else np.float32(0.8)}


class LearnedAdaptiveModel:
    name = "adaptive_learned"

    def __init__(self, epochs: int = 150, lr: float = 1e-2, rmssd_weight: float = 2.0, batch: int = 32,
                 seed: int = 42, threads: int | None = 8):
        self.epochs, self.lr, self.rmssd_weight, self.batch, self.seed, self.threads = epochs, lr, rmssd_weight, batch, seed, threads
        self.net = None

    def fit(self, table: pd.DataFrame) -> "LearnedAdaptiveModel":
        torch, nn = _torch()
        if self.threads:
            torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        segs = []
        for _, g in table.groupby("case", sort=False):
            t = g.ppg_time_s.to_numpy(float)
            segs.append({**_inputs(t), "ibi": np.r_[0.0, np.diff(t) * 1000.0].astype(np.float32),
                         "y": (g.deviation_ms.to_numpy(float) / DEV_SCALE).astype(np.float32)})
        net = build_network()
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        huber = nn.HuberLoss(delta=1.0, reduction="none")

        def pad(bt, key, T):
            arr = np.zeros((len(bt), T) + bt[0][key].shape[1:], np.float32)
            for i, s in enumerate(bt):
                arr[i, : len(s[key])] = s[key]
            return torch.from_numpy(arr)

        for _ in range(self.epochs):
            order = rng.permutation(len(segs))
            for b0 in range(0, len(segs), self.batch):
                bt = [segs[i] for i in order[b0: b0 + self.batch]]
                T = max(len(s["y"]) for s in bt)
                x, c, y, ibi = pad(bt, "x", T), pad(bt, "c", T), pad(bt, "y", T), pad(bt, "ibi", T)
                mask = pad([{"m": np.ones(len(s["y"]), np.float32)} for s in bt], "m", T)
                med = torch.tensor([s["med"] for s in bt])
                out = net(x, c, mask, med)
                loss = (huber(out, y) * mask).sum() / mask.sum()
                if self.rmssd_weight > 0:
                    m2 = (mask[:, 1:] * mask[:, :-1])[:, 1:]
                    cor = ibi[:, 1:] - torch.diff(out, dim=1) * DEV_SCALE
                    ecg = ibi[:, 1:] - torch.diff(y, dim=1) * DEV_SCALE

                    def rmssd(v):
                        dv = torch.diff(v, dim=1) * m2
                        return torch.sqrt((dv**2).sum(1) / m2.sum(1).clamp(min=1) + 1e-6)

                    loss = loss + self.rmssd_weight * torch.mean(torch.abs(rmssd(cor) - rmssd(ecg))) / DEV_SCALE
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        self.net = net.eval()
        return self

    def _tensors(self, t):
        torch, _ = _torch()
        d = _inputs(t)
        return (torch.from_numpy(d["x"])[None], torch.from_numpy(d["c"])[None], torch.ones(1, len(d["c"])),
                torch.tensor([d["med"]]))

    def predict_deviation(self, ppg_times_s: np.ndarray) -> np.ndarray:
        torch, _ = _torch()
        with torch.no_grad():
            return self.net(*self._tensors(ppg_times_s)).numpy().ravel().astype(float) * DEV_SCALE

    def predict_table(self, table: pd.DataFrame) -> np.ndarray:
        out = np.zeros(len(table))
        t = table.ppg_time_s.to_numpy(float)
        for _, idx in table.groupby("case", sort=False).indices.items():
            out[idx] = self.predict_deviation(t[idx])
        return out

    def recording_weights(self, ppg_times_s: np.ndarray) -> np.ndarray:
        """[prev, next, prev2, next2] in ms deviation per ms IBI, then intercept in ms."""
        torch, _ = _torch()
        x, c, m, med = self._tensors(ppg_times_s)
        with torch.no_grad():
            w = self.net.weights(c, m, med).numpy()[0]
        return np.r_[w[:4] * DEV_SCALE / X_SCALE, w[4] * DEV_SCALE]

    def save(self, path: str | Path) -> None:
        torch, _ = _torch()
        torch.save({"kind": "adaptive_learned", "state_dict": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path) -> "LearnedAdaptiveModel":
        torch, _ = _torch()
        obj = cls()
        obj.net = build_network()
        obj.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
        obj.net.eval()
        return obj
