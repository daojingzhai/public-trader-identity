"""Drop-one decomposition for ONE grid setting. Usage: d1_dropone.py <SETTING>.

Set GRAM_DIR=grams10R3 to decompose the R3 specification (near-touch pair as an
implied price move); the default reads the as-run grams.
"""

import json, os, sys
from pathlib import Path
import numpy as np

P2ROOT = Path(os.environ.get("R731_P2", "/path/to/scratch/r732_part2"))
GRAM_DIR = os.environ.get("GRAM_DIR", "grams10")
GRAMS = P2ROOT / GRAM_DIR
TAG = "R3" if GRAM_DIR.endswith("R3") else ""   # never clobber the as-run output
SETTING = sys.argv[1]
COINS = ["BTC", "ETH", "SOL"]
FIT_DAYS = list(range(11, 21)); EVAL_DAYS = list(range(21, 28))   # pre-specified window; Jul 28 has no panels,
                                  # and Jul 29-30 sit across a collection break
HORIZONS = [200, 500, 1000, 2000, 5000, 10000, 30000, 60000, 120000]
HJ = HORIZONS.index(1000)
PUBLIC = ["ret1m", "vol1m", "spreadBps", "ofi_1s", "ofi_30s", "bestImbalance",
          "nearImbalance", "lastPrint", "flowN_1s", "flowN_30s"]
MAX_IT, TOL, ALPHA = 200, 1e-8, 0.5

data, columns = {}, None
for coin in COINS:
    for d in FIT_DAYS + EVAL_DAYS:
        z = np.load(GRAMS / f"{coin}_202607{d}.npz", allow_pickle=True)
        if columns is None: columns = [str(c) for c in z["columns"]]
        g = {k: z[k] for k in ["XtX", "Xty", "yty", "colSums", "n"]}
        if g["Xty"].ndim == 3: g["Xty"] = g["Xty"][:, :, 0]; g["yty"] = g["yty"][:, 0]
        data[(coin, d)] = g
ci = {c: i for i, c in enumerate(columns)}
nD = len(COINS)
IDENT = [c for c in columns if c.startswith(f"{SETTING}_hot")]
COLS = PUBLIC + IDENT
lam = [r["lambda"] for r in json.loads((P2ROOT / "alarm_3coin.json").read_text())
       if r["spec"] == "Full_frozen" and r["est"] == "ridge" and r["horizonMs"] == 1000][0]

def pooled(days, idx):
    k = len(idx); G = np.zeros((nD+k, nD+k)); b = np.zeros(nD+k)
    yy = n = ysum = 0.0; csum = np.zeros(k)
    for c_i, coin in enumerate(COINS):
        for d in days:
            g = data[(coin, d)]
            G[c_i, c_i] += float(g["n"]); G[c_i, nD:] += g["XtX"][0, idx]
            G[nD:, nD:] += g["XtX"][np.ix_(idx, idx)]
            b[c_i] += g["Xty"][0, HJ]; b[nD:] += g["Xty"][idx, HJ]
            yy += float(g["yty"][HJ]); n += float(g["n"])
            csum += g["colSums"][idx]; ysum += g["Xty"][0, HJ]
    G[nD:, :nD] = G[:nD, nD:].T
    return G, b, yy, n, csum, ysum

def transform(G, b, csum, ysum, n, mu, sd):
    Gs = G.copy(); bs = b.copy(); nc = np.diag(G)[:nD]
    Gs[:nD, nD:] = (G[:nD, nD:] - np.outer(nc, mu)) / sd; Gs[nD:, :nD] = Gs[:nD, nD:].T
    F = G[nD:, nD:]
    Gs[nD:, nD:] = (F - np.outer(mu, csum) - np.outer(csum, mu) + n*np.outer(mu, mu)) / np.outer(sd, sd)
    bs[nD:] = (b[nD:] - mu*ysum) / sd
    return Gs, bs

def moments(idx):
    s = np.zeros(len(idx)); ss = np.zeros(len(idx)); n = 0.0
    for coin in COINS:
        for d in FIT_DAYS:
            g = data[(coin, d)]
            s += g["colSums"][idx]; ss += np.diag(g["XtX"])[idx]; n += float(g["n"])
    mu = s/n; sd = np.sqrt(np.maximum(ss/n - mu**2, 1e-12))
    return mu, sd

def solveCD(G, b, n, k):
    pen = np.zeros(nD + k); pen[nD:] = lam
    return np.linalg.solve(G / n + np.diag(pen), b / n)

def evalR2(cols):
    idx = [ci[c] for c in cols]
    mu, sd = moments(idx)
    Gf, bf, yyf, nf, cf, yf = pooled(FIT_DAYS, idx)
    Gfs, bfs = transform(Gf, bf, cf, yf, nf, mu, sd)
    beta = solveCD(Gfs, bfs, nf, len(idx))
    st = yt = 0.0
    for d in EVAL_DAYS:
        Ge, be, yye, ne, ce, ye = pooled([d], idx)
        Ges, bes = transform(Ge, be, ce, ye, ne, mu, sd)
        st += float(yye - 2*beta@bes + beta@Ges@beta); yt += yye
    return 100*(1 - st/yt), beta

full, betaFull = evalR2(COLS)
out = {"lambda": lam, "fullR2": full, "features": {}}
for j, c in enumerate(COLS):
    dropped, _ = evalR2([x for x in COLS if x != c])
    out["features"][c] = {"stdBeta": float(betaFull[nD+j]), "dropOneDeltaR2": full - dropped}
    print(f"{c:22s} beta {betaFull[nD+j]:+8.4f}  dropDR2 {full-dropped:+.3f}", flush=True)
(P2ROOT / f"contrib_{SETTING}{TAG}.json").write_text(json.dumps(out))
print("full R2", round(full, 2), "lambda", lam, flush=True)
