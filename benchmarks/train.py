#!/usr/bin/env python3
"""Train PAW and save its two outputs for every test recording.

    python benchmarks/train.py data/beats.npz outputs --kinds intervals,full --protocols cv,transfer,own --seed 42

cv: surgery, five folds of patients; transfer: trained on all surgical patients, applied to both wearables; own: finger clip,
trained on the other subjects of the same dataset. Finished files are skipped.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from data import load
from paw.model import PAW


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("beats")
    ap.add_argument("out", type=Path)
    ap.add_argument("--kinds", default="intervals,window,delay,trust,full")
    ap.add_argument("--protocols", default="cv,transfer,own")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    recs, t0 = load(a.beats), time.time()
    by = {s: [q for q in recs if q.set == s] for s in ("surgery", "finger clip", "wrist")}

    def fit(kind, qs, path, **kw):
        if path.exists():
            return PAW.load(path)
        m = PAW(kind, seed=a.seed, **kw).fit([q.example for q in qs])
        m.save(path)
        return m

    def apply(m, qs, out):
        for q in qs:
            o, p = m.run(q.train), m.parameters(q.train)
            out[f"{q.name}#dev"], out[f"{q.name}#hrv"] = np.float32(o.deviation_ms), np.float32(o.hrv_ibi_ms)
            out[f"{q.name}#par"] = np.array([p.a1, p.a2, p.q, np.median(p.s2), p.rho, o.gamma])

    for kind in a.kinds.split(","):
        tag = f"paw_{kind}" + ("" if a.seed == 42 else f"_seed{a.seed}")
        for prot in a.protocols.split(","):
            f, out = a.out / f"{tag}_{prot}.npz", {}
            if f.exists():
                continue
            if prot == "transfer":
                apply(fit(kind, by["surgery"], a.out / f"model_{tag}_all.npz"), by["finger clip"] + by["wrist"], out)
            else:
                qs, kw = by["surgery" if prot == "cv" else "finger clip"], {} if prot == "cv" else dict(epochs=30, batch=16, weight_decay=1e-3)
                for k in sorted({q.fold for q in qs}):
                    apply(fit(kind, [q for q in qs if q.fold != k], a.out / f"model_{tag}_{prot}{k}.npz", **kw), [q for q in qs if q.fold == k], out)
            np.savez_compressed(f, **out)
            print(f"{f.stem}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
