"""Order-arrival q-toggle for ONE grid setting, five horizons.

Usage: d2_qtoggle.py <SETTING>;  set R3=1 to scale the near-touch pair to an
implied price move, matching the specification used everywhere else.
"""

import json, os, sys
from pathlib import Path

import numpy as np
import polars as pl

P2ROOT = Path("/path/to/scratch/r732_part2")
LEDGER = "/path/to/toxicity/out/fullrun_ext/s2/makerFillLedger.parquet"
SETTING = sys.argv[1]
R3 = os.environ.get("R3") == "1"
TAG = "R3" if R3 else ""
VOL = json.loads((P2ROOT / "vol_scale.json").read_text()) if R3 else {}
OUT = P2ROOT / f"qtoggle_{SETTING}{TAG}.json"
COINS = ["BTC", "ETH", "SOL"]
FIT = list(range(11, 21))
EVAL = list(range(21, 28))   # pre-specified window; 29-30 sit across a break
ALL = FIT + EVAL
TARGETS = [500, 1000, 2000, 5000, 10000, 30000, 60000, 120000]
LAMS = np.logspace(-7, 1, 17)
PUBLIC = ["ret1m", "vol1m", "spreadBps", "ofi_1s", "ofi_30s", "bestImbalance",
          "nearImbalance", "lastPrint", "flowN_1s", "flowN_30s"]
LATENCY_S = 0.1
nD = len(COINS)

ledger = (pl.scan_parquet(LEDGER)
          .filter(pl.col("coin").is_in(COINS))
          .select("coin", "eventTime", "q")
          .collect()
          .with_columns(day=pl.col("eventTime").dt.day(), month=pl.col("eventTime").dt.month())
          .filter((pl.col("month") == 7) & pl.col("day").is_in(ALL)))
print("fills:", ledger.height, "| q values:", ledger["q"].unique().to_list(), flush=True)

IDENT = None
gram = {}
for coin in COINS:
    sub = ledger.filter(pl.col("coin") == coin)
    fillT = sub["eventTime"].dt.cast_time_unit("ns").cast(pl.Int64).to_numpy() / 1e9
    fillQ = sub["q"].to_numpy().astype(np.float64)
    fillDay = sub["day"].to_numpy()
    for d in ALL:
        pub = pl.read_parquet(P2ROOT / "public_v3" / f"{coin}_202607{d}.parquet")
        idn = pl.read_parquet(P2ROOT / "identity10" / f"{coin}_202607{d}.parquet")
        if R3:                       # same rescaling the grams carry, applied to the panel
            s = VOL[f"{coin}|202607{d}"]
            pub = pub.with_columns(nearImbalance=pl.col("nearImbalance") * s)
            col = f"{SETTING}_hotQNear"
            if col in idn.columns:
                idn = idn.with_columns((pl.col(col) * s).alias(col))
        df = pub.join(idn, on="t", how="inner")
        if IDENT is None:
            IDENT = [c for c in df.columns if c.startswith(f"{SETTING}_hot")]
            UNION = PUBLIC + IDENT
        need = UNION + [f"y_{ms}" for ms in TARGETS]
        df = df.with_columns([pl.col(c).cast(pl.Float64) for c in need])
        df = df.filter(pl.all_horizontal([pl.col(c).is_finite() for c in need]))
        gt = df["t"].cast(pl.Int64).to_numpy() / 1e9
        sel = fillDay == d
        fT, fQ = fillT[sel], fillQ[sel]
        keep = (fT >= gt[0]) & (fT - LATENCY_S <= gt[-1])
        fT, fQ = fT[keep], fQ[keep]
        rows = np.searchsorted(gt, fT - LATENCY_S, side="right") - 1
        ok = rows >= 0
        rows, fQ = rows[ok], fQ[ok]
        if len(rows) == 0:
            continue
        Xb = np.column_stack([df[c].to_numpy()[rows] for c in UNION])
        X = np.column_stack([np.ones(len(rows)), fQ[:, None] * Xb, Xb, fQ])
        Y = np.column_stack([df[f"y_{ms}"].to_numpy()[rows] for ms in TARGETS])
        gram[(coin, d)] = {"XtX": X.T @ X, "XtY": X.T @ Y, "yy": (Y * Y).sum(axis=0),
                           "csum": X.sum(axis=0), "n": len(rows)}
    print(coin, "grams", flush=True)
assert len(gram) >= 40, f"only {len(gram)} grams"
kU = len(UNION)
POS = {c: i for i, c in enumerate(UNION)}


def slice_ix(cols, useQ):
    xx = [1 + kU + POS[c] for c in cols]
    if not useQ:
        return xx
    return [1 + POS[c] for c in cols] + xx + [1 + 2 * kU]


def pooled(days, ix, hj):
    k = len(ix)
    G = np.zeros((nD + k, nD + k)); b = np.zeros(nD + k)
    yy = n = ysum = 0.0; csum = np.zeros(k)
    for c_i, coin in enumerate(COINS):
        for d in days:
            g = gram.get((coin, d))
            if g is None:
                continue
            full_ix = [0] + ix
            XtX = g["XtX"][np.ix_(full_ix, full_ix)]
            G[c_i, c_i] += XtX[0, 0]
            G[c_i, nD:] += XtX[0, 1:]
            G[nD:, nD:] += XtX[1:, 1:]
            XtY = g["XtY"][full_ix, hj]
            b[c_i] += XtY[0]; b[nD:] += XtY[1:]
            yy += float(g["yy"][hj]); n += XtX[0, 0]
            csum += g["csum"][ix]; ysum += XtY[0]
    G[nD:, :nD] = G[:nD, nD:].T
    return G, b, yy, n, csum, ysum


def transform(G, b, csum, ysum, n, mu, sd):
    Gs = G.copy(); bs = b.copy(); nc = np.diag(G)[:nD]
    Gs[:nD, nD:] = (G[:nD, nD:] - np.outer(nc, mu)) / sd; Gs[nD:, :nD] = Gs[:nD, nD:].T
    F = G[nD:, nD:]
    Gs[nD:, nD:] = (F - np.outer(mu, csum) - np.outer(csum, mu)
                    + n * np.outer(mu, mu)) / np.outer(sd, sd)
    bs[nD:] = (b[nD:] - mu * ysum) / sd
    return Gs, bs


def ridge(G, b, n, lam):
    pen = np.zeros(G.shape[0]); pen[nD:] = lam
    return np.linalg.solve(G / n + np.diag(pen), b / n)


def sse(G, b, yy, beta):
    return float(yy - 2 * beta @ b + beta @ G @ beta)


def fitEval(cols, useQ, hj):
    ix = slice_ix(cols, useQ)
    s = np.zeros(len(ix)); ss = np.zeros(len(ix)); n = 0.0
    for coin in COINS:
        for d in FIT:
            g = gram.get((coin, d))
            if g is None:
                continue
            s += g["csum"][ix]; ss += np.diag(g["XtX"])[ix]; n += g["XtX"][0, 0]
    mu = s / n; sd = np.sqrt(np.maximum(ss / n - mu ** 2, 1e-12))
    folds = [([d for d in FIT if d < vd], vd) for vd in FIT[1:]]
    vm = np.zeros(len(LAMS))
    for tr, vd in folds:
        G, b, yy, nt, cs, ys = pooled(tr, ix, hj)
        if nt == 0:
            continue
        Gts, bts = transform(G, b, cs, ys, nt, mu, sd)
        Gv, bv, yyv, nv, cv, yv = pooled([vd], ix, hj)
        if nv == 0:
            continue
        Gvs, bvs = transform(Gv, bv, cv, yv, nv, mu, sd)
        for li, lam in enumerate(LAMS):
            vm[li] += sse(Gvs, bvs, yyv, ridge(Gts, bts, nt, lam)) / nv
    lam = float(LAMS[int(np.argmin(vm))])
    Gf, bf, yyf, nf, cf, yf = pooled(FIT, ix, hj)
    Gfs, bfs = transform(Gf, bf, cf, yf, nf, mu, sd)
    beta = ridge(Gfs, bfs, nf, lam)
    days = {}
    for d in EVAL:
        Gd, bd, yyd, ndd, cd_, yd = pooled([d], ix, hj)
        if ndd == 0:
            continue
        Gds, bds = transform(Gd, bd, cd_, yd, ndd, mu, sd)
        days[d] = {"sse": sse(Gds, bds, yyd, beta), "yy": yyd, "n": ndd}
    return {"lambda": lam, "daily": days}


out = {}
for ms in TARGETS:
    hj = TARGETS.index(ms)
    for name, cols, useQ in [("P", PUBLIC, False), ("F", UNION, False),
                             ("Pq", PUBLIC, True), ("Fq", UNION, True)]:
        out[f"{name}_{ms}"] = fitEval(cols, useQ, hj)
        print(ms, name, "done", flush=True)
OUT.write_text(json.dumps(out))
print("wrote", OUT, flush=True)
