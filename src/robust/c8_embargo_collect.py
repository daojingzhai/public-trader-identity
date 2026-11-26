"""Collect the post-clamp feature-embargo runs into the three committed r3 summary JSONs.

Inputs (staged from the cluster clean803/): the reduced ridge grids c5_embargo_fit.py wrote for the
200ms and 300ms panels, plus the per-cut LightGBM run files already copied into
output/r3/embargo_gbt/{e200,e300}/. The no-embargo reference comes from the current main results
(results_grid_r3.json for ridge, gbt_r3/ for trees), so all three timings are post-clamp.

Writes output/r3/embargo200_ridge.json, embargo300_ridge.json and embargo_gbt.json, keeping the
key names each file already used so downstream readers do not move.

Usage: c8_embargo_collect.py <e200_ridge.json> <e300_ridge.json>
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[4]
SRC = ROOT / "lab/exp20260803/output/r3"
HORIZONS = [200, 500, 1000, 2000, 5000, 10000, 30000]
LAB = {200: "0.2s", 500: "0.5s", 1000: "1s", 2000: "2s", 5000: "5s", 10000: "10s", 30000: "30s"}
PANELS = [("Frozen score", "rawFrozenD10", "rawFrozenD20"),
          ("Rolling ten-day score", "rawRollD10", "rawRollD20")]
SCRATCH = "/path/to/scratch/clean803"


def r2(daily):
    return 100 * (1 - sum(d["sse"] for d in daily) / sum(d["yy"] for d in daily))


def pairedT(full, pub):
    diff = np.array([(p["sse"] - f["sse"]) / p["n"] for f, p in zip(full, pub)])
    return diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))


def ridgeTable(path):
    """Reduced c5 / main c1 output keyed by (spec, horizon), ridge on the un-winsorized arm."""
    runs = json.loads(pathlib.Path(path).read_text())
    return {(r["spec"], r["horizonMs"]): r for r in runs
            if r["est"] == "ridge" and r["arm"] == "nowinsor"}


def ridgeStat(table, cut, ms):
    pub, full = table[("Public", ms)]["daily"], table[(f"Full_{cut}", ms)]["daily"]
    p, f = r2(pub), r2(full)
    return p, 100 * (f / p - 1), pairedT(full, pub)


def gbtStat(root, cut, ms):
    d = json.loads((pathlib.Path(root) / f"{cut}_{ms}.json").read_text())
    p, f = r2(d["Public"]["daily"]), r2(d["Full"]["daily"])
    return p, 100 * (f / p - 1), pairedT(d["Full"]["daily"], d["Public"]["daily"])


def block(statD10, statD20):
    """The five-number cell both learners' summaries use."""
    p, g10, t10 = statD10
    _, g20, t20 = statD20
    return {"publicR2": round(p, 2), "d10GainPct": round(g10, 1), "d10T": round(t10, 1),
            "d20GainPct": round(g20, 1), "d20T": round(t20, 1)}


e200Path, e300Path = sys.argv[1], sys.argv[2]
main = ridgeTable(SRC / "results_grid_r3.json")
emb = {200: ridgeTable(e200Path), 300: ridgeTable(e300Path)}
rawRuns = {200: json.loads(pathlib.Path(e200Path).read_text()),
           300: json.loads(pathlib.Path(e300Path).read_text())}


def ridgeCells(level):
    """Cells for one embargo level, each carrying its post-clamp no-embargo reference."""
    out = []
    for panelName, d10, d20 in PANELS:
        for ms in HORIZONS:
            out.append({
                "panel": panelName, "horizon": LAB[ms], "horizonMs": ms,
                f"embargo{level}": block(ridgeStat(emb[level], d10, ms),
                                         ridgeStat(emb[level], d20, ms)),
                "noEmbargo": block(ridgeStat(main, d10, ms), ridgeStat(main, d20, ms))})
    return out


shared = {
    "estimator": "ridge", "arm": "nowinsor", "coins": ["BTC", "ETH", "SOL"],
    "fitDays": "2026-07-11..20", "evalDays": "2026-07-21..27",
    "rescale": "R3 (nearImbalance and each cut's hotQNear x prior-day realised 1s vol)",
    "unchanged": ["target", "variable list", "standardisation", "penalty grid",
                  "fit/eval split", "winsor bounds", "vol_scale"],
    "scripts": {"grams": "part2/b2_grams10.py", "rescale": "part2/e4_grid_r3_grams.py",
                "fit": "part2/c5_embargo_fit.py", "collect": "part2/c8_embargo_collect.py"},
    "validation": ("the same gram build and ridge driver run on the clean no-embargo panels "
                   f"({SCRATCH}/base) reproduce results_grid_r3.json cell for cell, so the "
                   "embargoed panels differ from the main specification only by the delay"),
}

(SRC / "embargo200_ridge.json").write_text(json.dumps({
    "what": ("Table 4 ridge cells under a 200ms feature embargo, recomputed on the post-clamp "
             "panels: every feature (public and identity) is delayed 200ms; the target is "
             "unchanged (forward return from the grid stamp t)."),
    "design": dict(shared, embargoMs=200, gramDir=f"{SCRATCH}/e200/grams10R3"),
    "cells": ridgeCells(200), "rawRidgeRuns": rawRuns[200]}, indent=1))

(SRC / "embargo300_ridge.json").write_text(json.dumps({
    "embargoMs": 300,
    "description": ("Every feature (public and identity) evaluated as of t-300ms; target "
                    "unchanged. Ridge only, arm nowinsor, R3 vol rescaling, post-clamp panels."),
    "design": dict(shared, gramDir=f"{SCRATCH}/e300/grams10R3"),
    "cells": ridgeCells(300), "raw": rawRuns[300]}, indent=1))

# ---- Gradient-boosted trees: the runs are already per-cut files, so only the summary is rebuilt
gbtCells = []
for ms in HORIZONS:
    for level in (200, 300):
        gbtCells.append({
            "panel": "Frozen score", "horizon": LAB[ms], "horizonMs": ms, "embargoMs": level,
            f"embargo{level}": block(gbtStat(SRC / f"embargo_gbt/e{level}", "rawFrozenD10", ms),
                                     gbtStat(SRC / f"embargo_gbt/e{level}", "rawFrozenD20", ms)),
            "noEmbargo": block(gbtStat(SRC / "gbt_r3", "rawFrozenD10", ms),
                               gbtStat(SRC / "gbt_r3", "rawFrozenD20", ms))})

(SRC / "embargo_gbt.json").write_text(json.dumps({
    "what": ("Table 4 GBT cells under 200ms and 300ms feature embargoes on the post-clamp "
             "panels: every feature (public and identity) is delayed; the target is unchanged. "
             "Frozen score only, both tail cuts. 'noEmbargo' is the committed main run."),
    "design": {"estimator": "LightGBM",
               "driver": "part2/c3_gbt_r3.py (panel root swapped by part2/c6_gbt_embargo.py)",
               "train": "2026-07-11..19", "valid": "20260720", "eval": "2026-07-21..27",
               "rescale": "R3, vol_scale.json shared across all three panel roots",
               "runFiles": "output/r3/embargo_gbt/{e200,e300}/<cut>_<horizonMs>.json",
               "noEmbargoRunFiles": "output/r3/gbt_r3/<cut>_<horizonMs>.json"},
    "cells": gbtCells}, indent=1))

print("wrote embargo200_ridge.json, embargo300_ridge.json, embargo_gbt.json")
