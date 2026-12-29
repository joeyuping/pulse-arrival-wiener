#!/usr/bin/env python3
"""PPG-to-ECG waveform translation as a route to HRV, on the strict cohort, same patient folds as Table S3.

Signal-to-signal models synthesize an ECG from the PPG waveform; R peaks are then detected on the synthetic ECG
and HRV is computed from them. Their papers report waveform fidelity (RMSE, Pearson r) and sometimes heart rate,
rarely beat timing or HRV. This script scores them the way the beat correctors of this work are scored.

Representative architectures, reimplemented from their papers and trained with the common protocol of that
literature (signals at 125 Hz, 4.1 s windows of 512 samples, PPG band-passed 0.5-8 Hz and ECG 3-45 Hz, each window
min-max scaled to [-1, 1]):

    unet       1-D U-Net trained with an L1 loss (deterministic regression; the generator family of
               P2E-WGAN, Chiu et al., Abdelgaber et al.)
    cardiogan  attention U-Net generator with a time-domain and a frequency-domain discriminator and an L1 term,
               trained on the paired windows (the generator and dual discriminators of CardioGAN,
               Sarkar & Etemad, AAAI 2021, without its cycle branch, which is only needed for unpaired data)

At test time the whole 300 s window is translated with 50% overlapping windows (overlap-add with a triangular
weight), upsampled to 500 Hz and passed through the same R-peak detector as the reference ECG. Scores:

    beat-time RMSE   synthetic R peaks matched to the reference R peaks (nearest within 150 ms after removing the
                     median offset), median removed, as for the beat correctors
    sens, ppv        fraction of reference beats with a synthetic peak / of synthetic peaks that match one
    HRV              from the synthetic R-R intervals after the same interval cleaning as every other method

    ecg125           floor of this pipeline: the reference ECG itself, filtered, decimated to 125 Hz and
                     upsampled again before detection

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper \
        python benchmarks/waveform_translation.py [unet|cardiogan|ecg125|summary] [fold]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt

from ppg2ecg.dataset import build_table, load_cohort, load_segment
from ppg2ecg.detection import detect_ecg_r
from ppg2ecg.evaluation import case_folds
from ppg2ecg.hrv import compare_hrv
from ppg2ecg.ibi import clean_ibi, times_from_ibi

STRICT = Path(os.environ.get("PPG2ECG_STRICT", "data/strict_clean427"))
OUT = Path(os.environ.get("PPG2ECG_RESULTS", "results/benchmark")) / "waveform_translation"
FS, DOWN, WIN = 500, 4, 512            # 500 Hz -> 125 Hz, 512-sample (4.1 s) windows
FS_LO = FS // DOWN
EPOCHS = int(os.environ.get("WT_EPOCHS", 30))
SEED = 42


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() and os.environ.get("WT_DEVICE", "cuda") == "cuda" else "cpu")


# ----------------------------------------------------------------------------------------------- data
def band(x, lo, hi, fs=FS):
    return sosfiltfilt(butter(3, [lo, hi], btype="band", fs=fs, output="sos"), np.nan_to_num(x))


def prep(seg):
    """Filtered, decimated (125 Hz) PPG and ECG of one window."""
    ppg = resample_poly(band(seg.ppg, 0.5, 8.0), 1, DOWN)
    ecg = resample_poly(band(seg.ecg, 3.0, 45.0), 1, DOWN)
    return ppg.astype(np.float32), ecg.astype(np.float32)


def scale(w):
    """Min-max to [-1, 1] along the last axis."""
    lo, hi = w.min(-1, keepdims=True), w.max(-1, keepdims=True)
    return 2 * (w - lo) / np.maximum(hi - lo, 1e-6) - 1


def windows(x, hop):
    starts = np.arange(0, len(x) - WIN + 1, hop)
    return np.stack([x[s:s + WIN] for s in starts]), starts


# ---------------------------------------------------------------------------------------------- models
def build(kind):
    import torch
    from torch import nn

    class Gate(nn.Module):              # additive attention gate of the attention U-Net
        def __init__(self, c):
            super().__init__()
            self.g, self.x, self.p = nn.Conv1d(c, c // 2, 1), nn.Conv1d(c, c // 2, 1), nn.Conv1d(c // 2, 1, 1)

        def forward(self, skip, up):
            return skip * torch.sigmoid(self.p(torch.relu(self.g(up) + self.x(skip))))

    class UNet(nn.Module):
        """Encoder: stride-2 convolutions (kernel 16, as in CardioGAN); decoder: transposed convolutions with skip
        connections, optionally gated by attention."""

        def __init__(self, ch=(32, 64, 128, 256, 256, 256), attention=False):
            super().__init__()
            self.down, self.up, self.gates = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
            c0 = 1
            for c in ch:
                self.down.append(nn.Sequential(nn.Conv1d(c0, c, 16, 2, 7), nn.BatchNorm1d(c), nn.LeakyReLU(0.2)))
                c0 = c
            rev = list(ch[::-1])
            for i, c in enumerate(rev[1:]):
                cin = rev[i] if i == 0 else rev[i] * 2
                self.up.append(nn.Sequential(nn.ConvTranspose1d(cin, c, 16, 2, 7), nn.BatchNorm1d(c), nn.ReLU()))
                self.gates.append(Gate(c) if attention else None)
            self.head = nn.ConvTranspose1d(rev[-1] * 2, 1, 16, 2, 7)

        def forward(self, x):
            skips = []
            for d in self.down:
                x = d(x)
                skips.append(x)
            skips = skips[:-1][::-1]
            for u, g, s in zip(self.up, self.gates, skips):
                x = u(x)
                x = torch.cat([g(s, x) if g is not None else s, x], 1)
            return torch.tanh(self.head(x))

    class Disc(nn.Module):              # PatchGAN-style critic; frequency version sees the log-magnitude STFT
        def __init__(self, cin, conv):
            super().__init__()
            layers, c0 = [], cin
            for c in (32, 64, 128):
                layers += [conv(c0, c, 4, 2, 1), nn.LeakyReLU(0.2)]
                c0 = c
            self.net = nn.Sequential(*layers, conv(c0, 1, 3, 1, 1))

        def forward(self, x):
            return self.net(x)

    if kind == "unet":
        return UNet(), None
    return UNet(attention=True), (Disc(1, nn.Conv1d), Disc(1, nn.Conv2d))


def stft_mag(x):
    import torch
    s = torch.stft(x[:, 0], n_fft=64, hop_length=8, window=torch.hann_window(64, device=x.device), return_complex=True)
    return torch.log1p(s.abs())[:, None]


def train(kind, X, Y, log):
    import torch
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    dev = device()
    G, D = build(kind)
    G = G.to(dev)
    D = tuple(d.to(dev) for d in D) if D else None
    optG = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
    optD = torch.optim.Adam([p for d in D for p in d.parameters()], 2e-4, betas=(0.5, 0.999)) if D else None
    X, Y = torch.from_numpy(X[:, None]).to(dev), torch.from_numpy(Y[:, None]).to(dev)
    bs, n = 64, len(X)
    for ep in range(EPOCHS):
        t0, tot = time.time(), 0.0
        for b in np.array_split(rng.permutation(n), n // bs):
            b = torch.from_numpy(b).to(dev)
            x, y = X[b], Y[b]
            fake = G(x)
            l1 = (fake - y).abs().mean()
            if D:
                mse = torch.nn.functional.mse_loss
                # discriminators (LSGAN)
                optD.zero_grad()
                ld = 0
                for d, f in zip(D, (lambda z: z, stft_mag)):
                    pr, pf = d(f(y)), d(f(fake.detach()))
                    ld = ld + mse(pr, torch.ones_like(pr)) + mse(pf, torch.zeros_like(pf))
                ld.backward()
                optD.step()
                adv = 0
                for d, f in zip(D, (lambda z: z, stft_mag)):
                    pf = d(f(fake))
                    adv = adv + mse(pf, torch.ones_like(pf))
                loss = adv + 30.0 * l1          # lambda = 30 as CardioGAN's reconstruction weight
            else:
                loss = l1
            optG.zero_grad()
            loss.backward()
            optG.step()
            tot += float(l1.detach()) * len(b)
        log(f"    {kind} epoch {ep + 1}/{EPOCHS}  L1 {tot / n:.4f}  {time.time() - t0:.0f}s")
    return G.eval()


def translate(G, ppg):
    """Whole-window translation, 50% overlap, triangular overlap-add."""
    import torch
    hop = WIN // 2
    pad = (-(len(ppg) - WIN) % hop)
    x = np.concatenate([ppg, ppg[-1:].repeat(pad)])
    w, starts = windows(x, hop)
    with torch.no_grad():
        dev = next(G.parameters()).device
        y = G(torch.from_numpy(scale(w).astype(np.float32)[:, None]).to(dev))[:, 0].cpu().numpy()
    tri = np.bartlett(WIN + 2)[1:-1]
    out, acc = np.zeros(len(x)), np.zeros(len(x))
    for s, yi in zip(starts, y):
        out[s:s + WIN] += tri * yi
        acc[s:s + WIN] += tri
    return (out / np.maximum(acc, 1e-6))[:len(ppg)]


# --------------------------------------------------------------------------------------------- scoring
def score(case, ecg_t, synth_hi):
    """Score R peaks detected on a 500 Hz synthetic ECG against the reference beat times ecg_t (s)."""
    r = detect_ecg_r(synth_hi, FS) / FS
    r = r[(r > ecg_t[0] - 0.3) & (r < ecg_t[-1] + 0.3)]
    row = {"case": case, "n_ref": len(ecg_t), "n_synth": len(r)}
    if len(r) < 3:
        return {**row, "sens": 0.0, "ppv": 0.0}
    near = lambda a, b: b[np.clip(np.searchsorted(b, a), 1, len(b) - 1) - (  # noqa: E731
        np.abs(b[np.clip(np.searchsorted(b, a), 1, len(b) - 1) - 1] - a)
        < np.abs(b[np.clip(np.searchsorted(b, a), 1, len(b) - 1)] - a))]
    off = np.median(near(ecg_t, r) - ecg_t)
    m = near(ecg_t, r - off)                      # nearest synthetic peak (offset-corrected) for each reference
    ok = np.abs(m - ecg_t) <= 0.150
    _, first = np.unique(m[ok], return_index=True)
    resid = (m[ok] - ecg_t[ok]) * 1000
    resid -= np.median(resid)
    ecg_ibi = np.diff(ecg_t) * 1000
    ibi = np.diff(r) * 1000
    t = times_from_ibi(r[0], clean_ibi(ibi))
    row.update({"sens": len(first) / len(ecg_t), "ppv": len(first) / len(r),
                "beat_time_rmse_ms": float(np.sqrt(np.mean(resid ** 2))),
                "beat_time_mae_ms": float(np.mean(np.abs(resid)))})
    row.update(compare_hrv(ecg_t[1:], ecg_ibi, t[1:], np.diff(t) * 1000))
    return row


# ------------------------------------------------------------------------------------------------ main
def cohort():
    segs = load_cohort(STRICT)
    table = build_table(segs)
    folds = case_folds(table, 5)
    fold_of = dict(zip(table.case, folds))
    segs = [s for s in segs if s.name in fold_of]
    return segs, fold_of, table


def run_fold(kind, k):
    import torch
    torch.set_num_threads(int(os.environ.get("PPG2ECG_TORCH_THREADS", 2)))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{kind}_f{k}.csv"
    if out.exists():
        return
    logf = open(OUT / f"{kind}_f{k}.log", "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    segs, fold_of, table = cohort()
    ref = {c: g.ecg_time_s.to_numpy(float) for c, g in table.groupby("case")}
    data = {}
    for s in segs:
        if fold_of[s.name] == k or kind != "ecg125":
            data[s.name] = prep(load_segment(STRICT / f"{s.name}.npz", load_waveforms=True))
    G = None
    if kind != "ecg125":
        Xs, Ys = [], []
        for name, (ppg, ecg) in data.items():
            if fold_of[name] == k:
                continue
            xw, _ = windows(ppg, WIN // 2)
            yw, _ = windows(ecg, WIN // 2)
            Xs.append(scale(xw))
            Ys.append(scale(yw))
        X, Y = np.concatenate(Xs).astype(np.float32), np.concatenate(Ys).astype(np.float32)
        log(f"  {kind} fold {k}: {len(X)} training windows")
        mp = OUT / "models" / f"{kind}_f{k}.pt"
        if mp.exists():
            G = build(kind)[0]
            G.load_state_dict(torch.load(mp, map_location="cpu"))
            G = G.to(device()).eval()
        else:
            G = train(kind, X, Y, log)
            mp.parent.mkdir(exist_ok=True)
            torch.save(G.state_dict(), mp)
    rows = []
    for name, (ppg, ecg) in data.items():
        if fold_of[name] != k:
            continue
        lo = ecg if G is None else translate(G, ppg)
        hi = resample_poly(lo, DOWN, 1)
        rows.append({**score(name, ref[name], hi), "fold": k})
        if G is not None:
            rows[-1]["pearson_r"] = float(np.corrcoef(scale(lo), scale(ecg))[0, 1])
    pd.DataFrame(rows).to_csv(out, index=False)
    log(f"  {kind} fold {k}: scored {len(rows)} windows")


def summary():
    d = pd.concat([pd.read_csv(p).assign(model=p.stem.rsplit("_f", 1)[0])
                   for p in sorted(OUT.glob("*_f[0-4].csv"))])
    cols = ["abs_err_mean_hr_bpm", "abs_err_sdnn_ms", "abs_err_rmssd_ms", "abs_err_hf_power_ms2", "abs_err_lf_hf_ratio",
            "beat_time_rmse_ms", "sens", "ppv", "pearson_r"]
    cols = [c for c in cols if c in d]
    pd.set_option("display.width", 220, "display.float_format", "{:.3f}".format)
    s = d.groupby("model")[cols].mean()
    s["n"] = d.groupby("model").size()
    s["rmssd_median"] = d.groupby("model").abs_err_rmssd_ms.median()
    print(s.to_string())
    s.to_csv(OUT / "summary.csv")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if what == "summary":
        summary()
    else:
        for k in ([int(sys.argv[2])] if len(sys.argv) > 2 else range(5)):
            run_fold(what, k)
