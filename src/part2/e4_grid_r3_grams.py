"""Rescale the wide grid grams into the R3 specification, by closed-form algebra.

Same identity as the placebo rescale: sigma is constant within a (coin, day) and the grams are
stored per coin-day, so multiplying the near-touch pair by that day's scale is exact on the
stored moments. Here the pair is the public nearImbalance and every setting's own hotQNear, so
each of the eight settings is re-expressed consistently in one pass.

Output: r732_part2/grams10R3/ mirroring grams10/
"""
import json
import os
from pathlib import Path

import numpy as np

P2ROOT = Path(os.environ.get("R731_P2", "/path/to/scratch/r732_part2"))
SRC, DST = P2ROOT / "grams10", P2ROOT / "grams10R3"
scale = json.loads((P2ROOT / "vol_scale.json").read_text())
DST.mkdir(parents=True, exist_ok=True)

written = 0
for src in sorted(SRC.glob("*.npz")):
    coin, day = src.stem.split("_")
    sigma = scale[f"{coin}|{day}"]
    z = np.load(src, allow_pickle=True)
    cols = [str(c) for c in z["columns"]]
    s = np.array([sigma if (c == "nearImbalance" or c.endswith("_hotQNear")) else 1.0
                  for c in cols])
    out = {k: z[k] for k in z.files}
    out["XtX"] = z["XtX"] * np.outer(s, s)
    out["Xty"] = z["Xty"] * (s[:, None, None] if z["Xty"].ndim == 3 else s[:, None])
    out["colSums"] = z["colSums"] * s
    np.savez_compressed(DST / src.name, **out)
    written += 1

print(f"rescaled {written} grams -> {DST}", flush=True)
print(f"scaled columns: {[c for c in cols if c == 'nearImbalance' or c.endswith('_hotQNear')]}")
