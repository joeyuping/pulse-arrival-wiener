#!/usr/bin/env python3
"""Recreate the results of the paper.

    python reproduce.py --check       are the packages and the raw data in place?
    python reproduce.py --tables      tables, figures and every number of the text from results/ (no data needed)
    python reproduce.py [--baselines FOLDER ...]   everything from the raw data (many hours; stops and resumes)

The black-box baselines are those of https://github.com/joeyuping/PPG-beat-timing-correction. Its train.py writes one file per learner;
pass the folder with --baselines to score them again. Without it, their published scores in results/scores.csv.gz are reused.
"""
import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT, B = ROOT / "reproduced", ROOT / "benchmarks"


def run(*cmd, **extra):
    print("\n>>>", " ".join(map(str, cmd)), flush=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(B), os.environ.get("PYTHONPATH", "")]), **extra)
    subprocess.run([sys.executable, *map(str, cmd)], check=True, env=env, cwd=ROOT)


def check() -> bool:
    sys.path[:0] = [str(ROOT / "src"), str(B)]
    import pandas as pd
    ok = True
    for m in ("numpy", "scipy", "pandas", "joblib", "matplotlib", "torch", "wfdb", "neurokit2"):
        have = importlib.util.find_spec(m) is not None
        ok &= have
        print(f"{'ok     ' if have else 'MISSING'} package {m}")
    from data import DALIA, PTT, VITALDB
    w = pd.read_csv(ROOT / "cohorts/surgery_windows.csv").dropna(subset=["fold"]).window
    n = sum((VITALDB / f"{x}.npz").exists() for x in w)
    for good, text in ((n == len(w), f"VitalDB: {n} of {len(w)} windows in {VITALDB}"), ((PTT / "RECORDS").exists(), f"pulse transit time dataset in {PTT}"),
                       (all((DALIA / f"S{k}/S{k}.pkl").exists() for k in range(1, 16)), f"PPG-DaLiA in {DALIA}")):
        ok &= good
        print(f"{'ok     ' if good else 'MISSING'} {text}")
    return ok


def upstroke(res):
    """The same filters with pulses timed at the steepest upstroke. Scores of the other methods are the published ones."""
    import pandas as pd
    beats, est, out = OUT / "beats_slope.npz", OUT / "outputs_slope", OUT / "scores_slope.csv.gz"
    if not beats.exists():
        run(B / "prepare_beats.py", beats, PAW_TIMING_POINT="slope")
    run(B / "train.py", beats, est, "--kinds", "intervals,full", "--protocols", "cv,transfer")
    run(B / "score.py", beats, est, out)
    new, old = pd.read_csv(out, low_memory=False).assign(point="slope"), pd.read_csv(ROOT / "results/scores_points.csv.gz", low_memory=False)
    pd.concat([new, old[(old.point != "slope") | ~old.model.isin(new.model)]]).to_csv(res / "scores_points.csv.gz", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tables", action="store_true")
    ap.add_argument("--baselines", nargs="*", default=[])
    a = ap.parse_args()
    if a.tables:
        return run(B / "paper.py")
    if a.check:
        sys.exit(0 if check() else 1)
    if not check():
        sys.exit("something is missing; see the README")
    OUT.mkdir(exist_ok=True)
    beats, est, res = OUT / "beats.npz", OUT / "outputs", OUT / "results"
    res.mkdir(exist_ok=True)
    if not beats.exists():
        run(B / "prepare_beats.py", beats)
    run(B / "train.py", beats, est)
    for s in (43, 44):
        run(B / "train.py", beats, est, "--kinds", "full", "--protocols", "cv", "--seed", s)
    run(B / "score.py", beats, est, res / "scores.csv.gz", *a.baselines)
    if not a.baselines:
        import pandas as pd
        new, old = (pd.read_csv(p / "scores.csv.gz", low_memory=False) for p in (res, ROOT / "results"))
        pd.concat([new, old[~old.model.isin(new.model)]]).to_csv(res / "scores.csv.gz", index=False)
    upstroke(res)
    run(B / "theory.py", beats, res / "theory.csv.gz", res / "spectra.csv")
    run(B / "examples.py", beats, res)
    run(B / "extras.py", beats, est, res)
    run(B / "paper.py", "--results", res, "--out", OUT / "paper")


if __name__ == "__main__":
    main()
