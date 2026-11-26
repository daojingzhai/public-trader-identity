"""Part 2 S5b: solve every spec x estimator x arm x horizon x definition on the Grams.

Specs: P1, P2, P12, P3(def), P4=P1+P3, P5=P1+P2+P3 for four score definitions.
Estimators: ridge (closed form), lasso and elastic net (coordinate descent with warm starts) on
the pooled Gram; coin intercepts unpenalized; features standardized with FIT moments; the
transformed design is [coin dummies, (x-mu)/sd], so b entries are z_j'y = (x_j'y - mu_j 1'y)/sd_j.
Tuning: expanding-day validation inside FIT (train 11..d-1, validate d); refit on FIT at the
best lambda; per-day EVAL SSE recorded for paired tests in s15.
"""
import itertools
import json
import os
from pathlib import Path

import numpy as np

P2ROOT = Path(os.environ.get("R731_P2", "/path/to/scratch/r731_part2"))
GRAM_DIR = os.environ.get("GRAM_DIR", "grams10")
TAG = "R3" if GRAM_DIR.endswith("R3") else ""
GRAMS = P2ROOT / GRAM_DIR
COINS = ["BTC", "ETH", "SOL"]
FIT_DAYS = list(range(11, 21))
EVAL_DAYS = list(range(21, 28))   # pre-specified window; 29-30 sit across a break
HORIZONS = [200, 500, 1000, 2000, 5000, 10000, 30000, 60000, 120000]
DEFS = ["rawFrozenD10", "rawFrozenD20", "contFrozenD10", "contFrozenD20",
        "rawRollD10", "rawRollD20", "contRollD10", "contRollD20",
        "rawFrozenD10ex5", "rawFrozenD10ex10"]
RIDGE_LAMBDAS = np.logspace(-7, 1, 17)
L1_LAMBDAS = np.logspace(-6, -1, 11)
MAX_CD_ITER, CD_TOL = 200, 1e-8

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

# FROZEN variable set (paper/tables/part2_variables.tex, Daojing 2026-07-31)
PUBLIC = ["ret1m", "vol1m", "spreadBps",                          # price state
          "ofi_1s", "ofi_30s", "bestImbalance", "nearImbalance",  # quote
          "lastPrint", "flowN_1s", "flowN_30s"]                   # flow
P3 = {d: [c for c in columns if c.startswith(f"{d}_hot")] for d in DEFS}  # incl Share/Contrib
PRICE = ["ret1m", "vol1m", "spreadBps"]                     # decision 8: identity block sees common price state
SPECS = {"Public": PUBLIC}
for d in DEFS:
    SPECS[f"Identity_{d}"] = P3[d] + PRICE
    SPECS[f"Full_{d}"] = PUBLIC + P3[d]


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
    k = len(mu)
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
    p = G.shape[0]
    pen = np.zeros(p); pen[nDum:] = lam
    return np.linalg.solve(G / n + np.diag(pen), b / n)


def solveCD(G, b, n, lam, alpha, beta0):
    Gn = G / n; bn = b / n
    beta = beta0.copy()
    diag = np.diag(Gn)
    for _ in range(MAX_CD_ITER):
        delta = 0.0
        for j in range(len(beta)):
            r = bn[j] - Gn[j] @ beta + diag[j] * beta[j]
            if j >= nDum and alpha > 0:
                r = np.sign(r) * max(abs(r) - lam * alpha, 0.0)
            new = r / (diag[j] + (lam * (1 - alpha) if j >= nDum else 0.0))
            delta = max(delta, abs(new - beta[j]))
            beta[j] = new
        if delta < CD_TOL:
            break
    return beta


def sse(G, b, yy, beta):
    return float(yy - 2 * beta @ b + beta @ G @ beta)


results = []
for specName, cols in SPECS.items():
    idx = [colIndex[c] for c in cols]
    mu, sd = fitMoments(idx)
    hjArm = list(itertools.product(range(len(HORIZONS)), range(2)))
    for hj, arm in hjArm:
        folds = [([d for d in FIT_DAYS if d < vd], vd) for vd in FIT_DAYS[1:]]
        # precompute transformed grams once per fold
        prepared = []
        for tr, vd in folds:
            G, b, yy, n, csum, ysum = pooledRaw(tr, idx, hj, arm)
            Gts, bts = transform(G, b, csum, ysum, n, mu, sd)
            Gv, bv, yyv, nv, csumV, ysumV = pooledRaw([vd], idx, hj, arm)
            Gvs, bvs = transform(Gv, bv, csumV, ysumV, nv, mu, sd)
            prepared.append((Gts, bts, n, Gvs, bvs, yyv, nv))
        Gf, bf, yyf, nf, csumF, ysumF = pooledRaw(FIT_DAYS, idx, hj, arm)
        Gfs, bfs = transform(Gf, bf, csumF, ysumF, nf, mu, sd)
        evalG = []
        for d in EVAL_DAYS:
            Ge, be, yye, ne, csumE, ysumE = pooledRaw([d], idx, hj, arm)
            Ges, bes = transform(Ge, be, csumE, ysumE, ne, mu, sd)
            evalG.append((d, Ges, bes, yye, ne))
        for estName, alpha, grid in [("ridge", 0.0, RIDGE_LAMBDAS),
                                     ("en", 0.5, L1_LAMBDAS)]:
            valMse = np.zeros(len(grid))
            warm = [np.zeros(Gfs.shape[0]) for _ in prepared]
            for li, lam in enumerate(grid):
                for fi, (Gts, bts, nt, Gvs, bvs, yyv, nv) in enumerate(prepared):
                    if estName == "ridge":
                        beta = solveRidge(Gts, bts, nt, lam)
                    else:
                        beta = solveCD(Gts, bts, nt, lam, alpha, warm[fi])
                        warm[fi] = beta
                    valMse[li] += sse(Gvs, bvs, yyv, beta) / nv
            lamBest = float(grid[int(np.argmin(valMse))])
            if estName == "ridge":
                beta = solveRidge(Gfs, bfs, nf, lamBest)
            else:
                beta = solveCD(Gfs, bfs, nf, lamBest, alpha, np.zeros(Gfs.shape[0]))
            daily = [{"day": d, "sse": sse(Ges, bes, yye, beta), "yy": yye, "n": ne}
                     for d, Ges, bes, yye, ne in evalG]
            results.append({"spec": specName, "est": estName,
                            "arm": ["nowinsor", "winsor"][arm],
                            "horizonMs": HORIZONS[hj], "lambda": lamBest, "daily": daily})
    print(specName, "done", flush=True)

(P2ROOT / f"results_grid{TAG}.json").write_text(json.dumps(results))
print(len(results), "runs written")
