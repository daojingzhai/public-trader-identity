"""Ridge benchmark on the embargoed grams (referee check for Table 4).

Same solver, standardisation, penalty grid, tuning scheme and fit/eval split as c1_fit_grid;
trimmed to what Table 4 needs: ridge only, unwinsorized arm, specs Public / Full_rawFrozenD10 /
Full_rawFrozenD20 / Full_rawRollD10 / Full_rawRollD20, horizons 200ms..30s (the 1m and 2m rows
were dropped from the paper). Gram directory and output path come from the environment.
"""
import json
import os
from pathlib import Path

import numpy as np

P2ROOT = Path(os.environ.get("R731_P2", "/path/to/scratch/r732_part2"))
GRAMS = P2ROOT / os.environ.get("GRAM_DIR", "grams10R3")
OUT = Path(os.environ.get("FIT_OUT", str(P2ROOT / "results_embargo_ridge.json")))
COINS = ["BTC", "ETH", "SOL"]
FIT_DAYS = list(range(11, 21))
EVAL_DAYS = list(range(21, 28))
GRAM_HORIZONS = [200, 500, 1000, 2000, 5000, 10000, 30000, 60000, 120000]  # gram column order
HORIZONS = [200, 500, 1000, 2000, 5000, 10000, 30000]                      # rows we fit
ARM = 0                                                                    # unwinsorized target
CUTS = ["rawFrozenD10", "rawFrozenD20", "rawRollD10", "rawRollD20"]
RIDGE_LAMBDAS = np.logspace(-7, 1, 17)

# load the per-coin-day grams
data = {}
columns = None
for coin in COINS:
    for d in FIT_DAYS + EVAL_DAYS:
        z = np.load(GRAMS / f"{coin}_202607{d}.npz", allow_pickle=True)
        if columns is None:
            columns = [str(c) for c in z["columns"]]
        data[(coin, d)] = {k: z[k] for k in ["XtX", "Xty", "yty", "colSums", "n"]}
colIndex = {c: i for i, c in enumerate(columns)}
nDum = len(COINS)

# FROZEN variable set (paper/tables/part2_variables.tex)
PUBLIC = ["ret1m", "vol1m", "spreadBps",
          "ofi_1s", "ofi_30s", "bestImbalance", "nearImbalance",
          "lastPrint", "flowN_1s", "flowN_30s"]
SPECS = {"Public": PUBLIC}
for cut in CUTS:
    SPECS[f"Full_{cut}"] = PUBLIC + [c for c in columns if c.startswith(f"{cut}_hot")]


def pooledRaw(days, idx, hj, arm):
    """Pooled raw-space Gram with coin dummies: G, b, yy, n, feature colsums, ysum."""
    k = len(idx)
    G = np.zeros((nDum + k, nDum + k)); b = np.zeros(nDum + k)
    yy = 0.0; n = 0.0; csum = np.zeros(k); ysum = 0.0
    for ci, coin in enumerate(COINS):
        for d in days:
            g = data[(coin, d)]
            G[ci, ci] += float(g["n"])
            G[ci, nDum:] += g["XtX"][0, idx]
            G[nDum:, nDum:] += g["XtX"][np.ix_(idx, idx)]
            b[ci] += g["Xty"][0, hj, arm]
            b[nDum:] += g["Xty"][idx, hj, arm]
            yy += float(g["yty"][hj, arm]); n += float(g["n"])
            csum += g["colSums"][idx]; ysum += g["Xty"][0, hj, arm]
    G[nDum:, :nDum] = G[:nDum, nDum:].T
    return G, b, yy, n, csum, ysum


def transform(G, b, csum, ysum, n, mu, sd):
    """Raw pooled Gram -> [dummies, standardized features] space."""
    Gs = G.copy(); bs = b.copy()
    nc = np.diag(G)[:nDum]
    Gs[:nDum, nDum:] = (G[:nDum, nDum:] - np.outer(nc, mu)) / sd
    Gs[nDum:, :nDum] = Gs[:nDum, nDum:].T
    F = G[nDum:, nDum:]
    Gs[nDum:, nDum:] = (F - np.outer(mu, csum) - np.outer(csum, mu)
                        + n * np.outer(mu, mu)) / np.outer(sd, sd)
    bs[nDum:] = (b[nDum:] - mu * ysum) / sd
    return Gs, bs


def fitMoments(idx):
    s = np.zeros(len(idx)); ss = np.zeros(len(idx)); n = 0.0
    for coin in COINS:
        for d in FIT_DAYS:
            g = data[(coin, d)]
            s += g["colSums"][idx]
            ss += np.diag(g["XtX"])[idx]
            n += float(g["n"])
    mu = s / n
    sd = np.sqrt(np.maximum(ss / n - mu ** 2, 1e-12))
    return mu, sd


def solveRidge(G, b, n, lam):
    pen = np.zeros(G.shape[0]); pen[nDum:] = lam
    return np.linalg.solve(G / n + np.diag(pen), b / n)


def sse(G, b, yy, beta):
    return float(yy - 2 * beta @ b + beta @ G @ beta)


# expanding-day validation inside FIT, refit at the best lambda, per-day EVAL SSE
results = []
for specName, cols in SPECS.items():
    idx = [colIndex[c] for c in cols]
    mu, sd = fitMoments(idx)
    for ms in HORIZONS:
        hj = GRAM_HORIZONS.index(ms)
        prepared = []
        for vd in FIT_DAYS[1:]:
            tr = [d for d in FIT_DAYS if d < vd]
            G, b, yy, n, csum, ysum = pooledRaw(tr, idx, hj, ARM)
            Gts, bts = transform(G, b, csum, ysum, n, mu, sd)
            Gv, bv, yyv, nv, csumV, ysumV = pooledRaw([vd], idx, hj, ARM)
            Gvs, bvs = transform(Gv, bv, csumV, ysumV, nv, mu, sd)
            prepared.append((Gts, bts, n, Gvs, bvs, yyv, nv))
        valMse = np.zeros(len(RIDGE_LAMBDAS))
        for li, lam in enumerate(RIDGE_LAMBDAS):
            for Gts, bts, nt, Gvs, bvs, yyv, nv in prepared:
                valMse[li] += sse(Gvs, bvs, yyv, solveRidge(Gts, bts, nt, lam)) / nv
        lamBest = float(RIDGE_LAMBDAS[int(np.argmin(valMse))])
        Gf, bf, yyf, nf, csumF, ysumF = pooledRaw(FIT_DAYS, idx, hj, ARM)
        Gfs, bfs = transform(Gf, bf, csumF, ysumF, nf, mu, sd)
        beta = solveRidge(Gfs, bfs, nf, lamBest)
        daily = []
        for d in EVAL_DAYS:
            Ge, be, yye, ne, csumE, ysumE = pooledRaw([d], idx, hj, ARM)
            Ges, bes = transform(Ge, be, csumE, ysumE, ne, mu, sd)
            daily.append({"day": d, "sse": sse(Ges, bes, yye, beta), "yy": yye, "n": ne})
        results.append({"spec": specName, "est": "ridge", "arm": "nowinsor",
                        "horizonMs": ms, "lambda": lamBest, "daily": daily})
    print(specName, "done", flush=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(results))
print(len(results), "runs written to", OUT)
