"""Part 2 S5a: sufficient statistics (Grams) for ONE coin-day.

Usage: s14a_grams.py <COIN> <YYYYMMDD>
Joins the public and identity panels, keeps rows where every feature and the 60s target are
finite (common mask: all horizons defined, costs the last minute of the day), and writes
  XtX (F x F), Xty (F x 8 x 2 arms), yty (8 x 2), colSums (for means), n, columns
with X = [1, features...] raw (standardization happens in the solve stage from FIT moments).
Arm 0 = raw target, arm 1 = winsorized at FIT-window per-coin 0.5/99.5 bounds.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

P2ROOT = Path(os.environ.get("R731_P2", "/path/to/scratch/r731_part2"))
OUTPUT = P2ROOT / "grams10"
HORIZONS = [200, 500, 1000, 2000, 5000, 10000, 30000, 60000, 120000]

coin, dayStr = sys.argv[1], sys.argv[2]
OUTPUT.mkdir(parents=True, exist_ok=True)

pub = pl.read_parquet(P2ROOT / "public_v3" / f"{coin}_{dayStr}.parquet")
ident = pl.read_parquet(P2ROOT / "identity10" / f"{coin}_{dayStr}.parquet")
df = pub.join(ident, on="t", how="inner")

targetCols = [f"y_{ms}" for ms in HORIZONS]
featureCols = [c for c in df.columns if c not in targetCols + ["t", "mid", "sn", "sc", "lw",
                                                              "n", "lastTime"]]
df = df.with_columns([pl.col(c).cast(pl.Float64) for c in featureCols + targetCols])
mask = pl.all_horizontal([pl.col(c).is_finite() for c in featureCols + targetCols])
df = df.filter(mask)

bounds = json.loads((P2ROOT / "winsor_bounds.json").read_text())[coin]
X = np.column_stack([np.ones(df.height)] + [df[c].to_numpy() for c in featureCols])
XtX = X.T @ X
colSums = X.sum(axis=0)
Xty = np.zeros((X.shape[1], len(HORIZONS), 2))
yty = np.zeros((len(HORIZONS), 2))
for j, ms in enumerate(HORIZONS):
    yRaw = df[f"y_{ms}"].to_numpy()
    lo, hi = bounds[str(ms)]
    yW = np.clip(yRaw, lo, hi)
    for a, y in enumerate([yRaw, yW]):
        Xty[:, j, a] = X.T @ y
        yty[j, a] = float(y @ y)

np.savez_compressed(OUTPUT / f"{coin}_{dayStr}.npz",
                    XtX=XtX, Xty=Xty, yty=yty, colSums=colSums, n=df.height,
                    columns=np.array(["intercept"] + featureCols))
print(coin, dayStr, df.height, "rows,", len(featureCols), "features")
