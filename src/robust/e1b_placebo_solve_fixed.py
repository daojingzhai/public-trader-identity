"""Evaluation step of the block-resolution placebo, with the corrupt-denominator guard.

Same estimator as e1b_placebo_solve.py (ridge, penalty by expanding-day validation inside the
fitting window, refit on the whole window, one evaluation pass), plus one fix.

THE DEFECT. hotShare and hotContrib are built in e1_placebo_blockres.py as

    share   = den / allT          contrib = (tb - ta) / allT

with `allT` the exchange's total top-of-book depth in USD and `den = tb + ta` the cohort's own
top-of-book depth. The cohort's depth is part of the book, so |share| <= 1 and |contrib| <= 1 by
construction. The only guard in the builder is `allT > 0`. On a handful of 100 ms grid points
the joined BBO depth collapses to $44-$1,000 against a ~$930k median (55 such points on BTC
2026-07-27 alone), and any cohort resting at the touch at those instants gets share ~ 10^3.
Those points land in the evaluation window while the fit-window sd is ~0.09, so the standardised
evaluation design carries ~10^4-sigma leverage and any nonzero coefficient on those two columns
destroys the evaluation SSE.

THE FIX. The structural bound is checkable from the stored grams alone: E[share^2] over a
coin-day cannot exceed 1. Coin-days that violate it are dropped from both the fitting and the
evaluation window, identically for the real cohort and every placebo draw. The permanent fix
belongs upstream in e1_placebo_blockres.py -- clip the two ratios to their structural bound --
but that needs a full replay; this reproduces the same numbers from the staged grams.

Usage: e1b_placebo_solve_fixed.py <CUT> [MODE]
  MODE = guard  (default) drop structurally impossible coin-days from both windows
         eval27          drop only 2026-07-27 from the evaluation window
         nosharecontrib  keep every day but drop hotShare and hotContrib from the identity block
         asrun           no fix, reproduces the committed JSON
Output: {P2ROOT}/placebo_blockres_{CUT}{SUFFIX}_fixed.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

CUT = sys.argv[1]
MODE = sys.argv[2] if len(sys.argv) > 2 else "guard"
P2ROOT = Path(os.environ.get("R731_P2", "/path/to/scratch/r732_part2"))
SUFFIX = os.environ.get("GRAM_SUFFIX", "")
GRAMS = P2ROOT / f"placebo_grams_{CUT}{SUFFIX}"
OUT = Path(os.environ.get("OUT_JSON", P2ROOT / f"placebo_blockres_{CUT}{SUFFIX}_fixed.json"))
COINS = ["BTC", "ETH", "SOL"]
FIT_DAYS = list(range(11, 21))
EVAL_DAYS = list(range(21, 28))
HORIZONS = [200, 500, 1000, 2000, 5000, 10000, 30000, 60000, 120000]
LAMBDAS = np.logspace(-7, 1, 17)
nPub = 10
nD_ = 3
BOUNDED = ("hotShare", "hotContrib")          # ratios with a structural bound of 1 in absolute value

# ---- stitch the per-batch grams into one cohort axis per coin-day
store, names, colNames = {}, [], None
for coin in COINS:
    for d in FIT_DAYS + EVAL_DAYS:
        parts = sorted(GRAMS.glob(f"{coin}_202607{d}_b*.npz"))
        if not parts:
            continue
        XtX, Xty, colSums, cohorts = [], [], [], []
        yty = n = None
        for f in parts:
            z = np.load(f, allow_pickle=True)
            XtX.append(z["XtX"]); Xty.append(z["Xty"]); colSums.append(z["colSums"])
            cohorts += [str(c) for c in z["cohorts"]]
            yty = z["yty"] if yty is None else yty
            n = int(z["n"]) if n is None else n
            colNames = [str(c) for c in z["columns"]]
        store[(coin, d)] = {"XtX": np.concatenate(XtX), "Xty": np.concatenate(Xty),
                            "colSums": np.concatenate(colSums), "yty": yty, "n": n}
        if not names:
            names = cohorts
assert store, f"no grams under {GRAMS}"
for (coin, d), g in store.items():
    assert g["XtX"].shape[0] == len(names), f"cohort count mismatch at {coin} {d}"
expected = 1 + pl.read_parquet(P2ROOT / "placebo_sets10" / f"{CUT}.parquet")["draw"].n_unique()
assert len(names) == expected, f"{CUT}: {len(names)} cohorts on the gram axis, {expected} expected"
assert len(store) == len(COINS) * len(FIT_DAYS + EVAL_DAYS), f"{CUT}: {len(store)} coin-days"
draws = np.array([-1 if c == "creal" else int(c[1:]) for c in names])
nDraw = len(names)

# ---- the guard: a coin-day whose bounded ratios exceed E[x^2] = 1 for ANY cohort has a
# collapsed depth denominator and is unusable for every cohort.
bounded = [colNames.index(c) for c in BOUNDED]
badDays = set()
for (coin, d), g in store.items():
    ms = np.einsum("jkk->jk", g["XtX"])[:, bounded] / g["XtX"][0, 0, 0]
    if ms.max() > 1.0:
        badDays.add((coin, d))
COLS_DROP = set()
if MODE == "guard":
    fitDays, evalDays, drop = FIT_DAYS, EVAL_DAYS, badDays
elif MODE == "eval27":
    fitDays, evalDays, drop = FIT_DAYS, [d for d in EVAL_DAYS if d != 27], set()
elif MODE == "nosharecontrib":
    fitDays, evalDays, drop = FIT_DAYS, EVAL_DAYS, set()
    COLS_DROP = {c - 1 for c in bounded}       # gram col index -> design col index
else:
    fitDays, evalDays, drop = FIT_DAYS, EVAL_DAYS, set()
useDay = {(c, d): (c, d) not in drop for c in COINS for d in FIT_DAYS + EVAL_DAYS}
print(f"{CUT} [{MODE}]: {len(store)} coin-days, {nDraw} cohorts; structurally impossible "
      f"coin-days = {sorted(badDays)}; dropped = {sorted(drop)}", flush=True)


def pooled(days, cols, hj, j):
    """Pool one cohort's gram over days with per-coin intercepts."""
    k = len(cols)
    G = np.zeros((nD_ + k, nD_ + k)); b = np.zeros(nD_ + k)
    yy = n = ysum = 0.0; csum = np.zeros(k)
    for ci, coin in enumerate(COINS):
        for d in days:
            g = store.get((coin, d))
            if g is None or not useDay[(coin, d)]:
                continue
            ix = [0] + [c + 1 for c in cols]
            XtX = g["XtX"][j][np.ix_(ix, ix)]
            G[ci, ci] += XtX[0, 0]
            G[ci, nD_:] += XtX[0, 1:]
            G[nD_:, nD_:] += XtX[1:, 1:]
            Xty = g["Xty"][j][ix, hj]
            b[ci] += Xty[0]; b[nD_:] += Xty[1:]
            yy += float(g["yty"][hj]); n += XtX[0, 0]
            csum += g["colSums"][j][[c + 1 for c in cols]]; ysum += Xty[0]
    G[nD_:, :nD_] = G[:nD_, nD_:].T
    return G, b, yy, n, csum, ysum


def transform(G, b, csum, ysum, n, mu, sd):
    Gs = G.copy(); bs = b.copy(); nc = np.diag(G)[:nD_]
    Gs[:nD_, nD_:] = (G[:nD_, nD_:] - np.outer(nc, mu)) / sd
    Gs[nD_:, :nD_] = Gs[:nD_, nD_:].T
    F = G[nD_:, nD_:]
    Gs[nD_:, nD_:] = (F - np.outer(mu, csum) - np.outer(csum, mu)
                      + n * np.outer(mu, mu)) / np.outer(sd, sd)
    bs[nD_:] = (b[nD_:] - mu * ysum) / sd
    return Gs, bs


def moments(cols, j):
    s = np.zeros(len(cols)); ss = np.zeros(len(cols)); n = 0.0
    for coin in COINS:
        for d in fitDays:
            g = store.get((coin, d))
            if g is None or not useDay[(coin, d)]:
                continue
            ix = [c + 1 for c in cols]
            s += g["colSums"][j][ix]; ss += np.diag(g["XtX"][j])[ix]; n += g["XtX"][j][0, 0]
    mu = s / n
    return mu, np.sqrt(np.maximum(ss / n - mu ** 2, 1e-12))


def ridge(G, b, n, lam):
    pen = np.zeros(G.shape[0]); pen[nD_:] = lam
    return np.linalg.solve(G / n + np.diag(pen), b / n)


def sse(G, b, yy, beta):
    return float(yy - 2 * beta @ b + beta @ G @ beta)


def evalR2(cols, hj, j):
    """Out-of-sample R2 for one cohort's column set, penalty chosen inside the fit window."""
    mu, sd = moments(cols, j)
    folds = [([d for d in fitDays if d < vd], vd) for vd in fitDays[1:]]
    vm = np.zeros(len(LAMBDAS))
    for tr, vd in folds:
        G, b, yy, nt, cs, ys = pooled(tr, cols, hj, j)
        if nt == 0:
            continue
        Gts, bts = transform(G, b, cs, ys, nt, mu, sd)
        Gv, bv, yyv, nv, cv, yv = pooled([vd], cols, hj, j)
        if nv == 0:
            continue
        Gvs, bvs = transform(Gv, bv, cv, yv, nv, mu, sd)
        for li, lam in enumerate(LAMBDAS):
            vm[li] += sse(Gvs, bvs, yyv, ridge(Gts, bts, nt, lam)) / nv
    lam = float(LAMBDAS[int(np.argmin(vm))])
    Gf, bf, yyf, nf, cf, yf = pooled(fitDays, cols, hj, j)
    Gfs, bfs = transform(Gf, bf, cf, yf, nf, mu, sd)
    beta = ridge(Gfs, bfs, nf, lam)
    Ge, be, yye, ne, ce, ye = pooled(evalDays, cols, hj, j)
    Ges, bes = transform(Ge, be, ce, ye, ne, mu, sd)
    return 100 * (1 - sse(Ges, bes, yye, beta) / yye)


PUB = [c for c in range(nPub) if c not in COLS_DROP]
FULL = [c for c in range(nPub + 11) if c not in COLS_DROP]
realIdx = int(np.where(draws == -1)[0][0])

report = {"mode": MODE, "droppedCoinDays": sorted(f"{c}_{d}" for c, d in drop)}
for ms in HORIZONS:
    hj = HORIZONS.index(ms)
    pubR2 = evalR2(PUB, hj, realIdx)          # public block is identical across cohorts
    realInc = evalR2(FULL, hj, realIdx) - pubR2
    incs = np.array([evalR2(FULL, hj, j) - pubR2 for j in range(nDraw) if j != realIdx])
    ge = int((incs >= realInc).sum())
    report[str(ms)] = {
        "draws": [float(x) for x in incs],
        "publicR2": pubR2, "realIncrement": realInc,
        "placeboMean": float(incs.mean()), "placeboSd": float(incs.std(ddof=1)),
        "placeboP95": float(np.quantile(incs, 0.95)), "placeboMax": float(incs.max()),
        "placeboMin": float(incs.min()), "nPlacebo": int(len(incs)),
        "pValue": (1 + ge) / (len(incs) + 1),
        "maxShareOfReal": float(incs.max() / realInc) if realInc else None}
    r = report[str(ms)]
    print(f"{ms:6d}ms  public {pubR2:6.2f}  real {realInc:+.4f}  placebo mean "
          f"{r['placeboMean']:+.4f} p95 {r['placeboP95']:+.4f} max {r['placeboMax']:+.4f} "
          f"min {r['placeboMin']:+.4f}  p={r['pValue']:.4f}", flush=True)
OUT.write_text(json.dumps(report, indent=1))
print("wrote", OUT, flush=True)
