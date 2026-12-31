"""Command line: ``paw predict``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .correct import correct_beats, correct_ppg
from .model import PAW

PRETRAINED = Path(__file__).resolve().parents[2] / "pretrained"


def _read(path: Path, fs):
    if path.suffix == ".npz":
        with np.load(path) as z:
            if "ppg" in z.files:
                return "waveform", np.asarray(z["ppg"], float), float(z["fs"]) if "fs" in z.files else fs
            return "times", np.asarray(z["ppg_times_s"], float), None
    df = pd.read_csv(path)
    if "ppg_time_s" in df:
        return "times", df["ppg_time_s"].to_numpy(float), None
    if "ppg" in df:
        return "waveform", df["ppg"].to_numpy(float), fs
    raise SystemExit("the CSV needs a column 'ppg' (waveform) or 'ppg_time_s' (pulse times)")


def predict(a):
    kind, x, fs = _read(a.input, a.fs)
    path = a.model or PRETRAINED / ("paw_full.npz" if kind == "waveform" else "paw_intervals.npz")
    if not path.exists():
        raise SystemExit(f"{path} not found; install with 'pip install -e .' from the repository, or pass --model")
    if kind == "waveform" and not fs:
        raise SystemExit("pass the sampling rate with --fs (or store 'fs' in the .npz)")
    m = PAW.load(path)
    r = correct_ppg(m, x, fs, ppg_polarity=a.polarity, gate=a.gate) if kind == "waveform" else correct_beats(m, x)
    a.out.mkdir(parents=True, exist_ok=True)
    r.beats.to_csv(a.out / "beats.csv", index=False, float_format="%.7g")
    r.windows.to_csv(a.out / "windows.csv", index=False, float_format="%.4g")
    c, u = r.hrv(), r.prv()
    (a.out / "hrv.json").write_text(json.dumps({"corrected": c, "uncorrected": u, "coverage": r.coverage()}, indent=2), encoding="utf-8")
    print(f"RMSSD {c['rmssd_ms']:.1f} ms (uncorrected {u['rmssd_ms']:.1f}), SDNN {c['sdnn_ms']:.1f} ms, HR {c['mean_hr_bpm']:.1f} bpm; "
          f"{r.coverage():.0%} of the recording used\nwrote beats.csv, windows.csv and hrv.json to {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="paw", description="HRV from PPG with the pulse-arrival Wiener filter")
    p = ap.add_subparsers(required=True).add_parser("predict", help="PPG waveform or pulse times -> beat times and HRV")
    p.add_argument("input", type=Path, help=".npz with ppg and fs (or ppg_times_s), or .csv with a column ppg or ppg_time_s")
    p.add_argument("--fs", type=float, help="sampling rate of a waveform in a .csv")
    p.add_argument("--model", type=Path, help="default: pretrained/paw_full.npz for a waveform, paw_intervals.npz for times")
    p.add_argument("--polarity", default="auto", choices=["auto", "as_recorded", "inverted"])
    p.add_argument("--gate", action="store_true", help="reject segments that do not look like a PPG (wrist, motion)")
    p.add_argument("--out", type=Path, default=Path("paw_out"))
    p.set_defaults(func=predict)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
