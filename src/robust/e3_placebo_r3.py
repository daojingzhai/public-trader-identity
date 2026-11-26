"""Re-express the placebo grams under R3, by closed-form rescaling rather than a rebuild.

R3 turns the near-touch imbalance pair into an implied price move: nearImbalance and its identity
twin hotQNear are each multiplied by that coin's realised one-second return volatility on the
previous day. Because sigma is constant within a (coin, day) and the grams are stored per
coin-day, this is exact algebra on the stored moments -- scaling column k by c sends
XtX -> XtX * outer(s,s), Xty -> Xty * s, colSums -> colSums * s, with yty and n untouched. No
replay and no repanelling.

Usage: e3_placebo_r3.py <CUT>
Output: r732_part2/placebo_grams_{CUT}R3/ mirroring the input directory
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

CUT = sys.argv[1]
P2ROOT = Path(os.environ.get("R731_P2", "/path/to/scratch/r732_part2"))
SRC = P2ROOT / f"placebo_grams_{CUT}"
DST = P2ROOT / f"placebo_grams_{CUT}R3"
SCALED = ("nearImbalance", "hotQNear")            # the public variable and its identity twin

scale = json.loads((P2ROOT / "vol_scale.json").read_text())
DST.mkdir(parents=True, exist_ok=True)

written = 0
for src in sorted(SRC.glob("*.npz")):
    coin, day, _ = src.stem.split("_")            # {coin}_{yyyymmdd}_b{nn}
    sigma = scale[f"{coin}|{day}"]
    z = np.load(src, allow_pickle=True)
    cols = [str(c) for c in z["columns"]]
    s = np.ones(len(cols))
    for name in SCALED:
        s[cols.index(name)] = sigma
    # one scale vector applied on both axes of every cohort's gram
    XtX = z["XtX"] * np.outer(s, s)[None, :, :]
    Xty = z["Xty"] * s[None, :, None]
    colSums = z["colSums"] * s[None, :]
    np.savez_compressed(DST / src.name, XtX=XtX, Xty=Xty, yty=z["yty"], colSums=colSums,
                        n=z["n"], cohorts=z["cohorts"], columns=z["columns"])
    written += 1

print(f"{CUT}: rescaled {written} grams -> {DST}", flush=True)
