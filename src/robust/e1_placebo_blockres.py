"""Block-resolution placebo grams for ONE cut, coin and day (fused s28+s29).

Why this exists: the replay engine keeps one PriceTree per scheme and touches every scheme on
every order event, so 201 cohorts is 20x the inner work of the 10-scheme grid replay. The old
placebo avoided that by rebuilding the book once and snapshotting cohorts on a 1-second clock
with an inner `for user in band: for draw in drawsOf[user]` loop -- about 4,000 dict updates
per snapshot, which does not survive a 10x finer clock.

Here the per-draw aggregation is vectorised instead: each snapshot gathers its in-band
(wallet, usd) pairs once (cost independent of the number of cohorts) and a batched sparse
product M(201 x W) @ D(W x batch) aggregates every cohort at once. Features are accumulated
straight into gram matrices, so the 174M-row per-coin-day quote series is never materialised.

Quote features follow s29 exactly (qTop, qNear, share, contrib, OFI) but on the 100ms grid,
with OFI taken over 10 and 300 grid steps for the 1s and 30s windows, applied identically to
the real cohort (draw -1) and the 200 placebo draws so the comparison stays internally exact.

Usage: e1_placebo_blockres.py <CUT> <COIN> <YYYYMMDD>
Output: r732_part2/placebo_grams_{CUT}/{coin}_{day}.npz
"""
import bisect
import glob
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse

CUT, coin, dayStr = sys.argv[1], sys.argv[2], sys.argv[3]
P2ROOT = Path(os.environ.get("R731_P2", "/path/to/scratch/r732_part2"))
TAPE = P2ROOT.parent / "r732_wallet_tape"
BBO_ROOT = Path("/path/to/toxicity/part1/out/bbo_depth_v2")  # has bidDepthUsd/askDepthUsd
OUTPUT = P2ROOT / f"placebo_grams_{CUT}"
OUTPUT.mkdir(exist_ok=True, parents=True)

STEP_MS = 100
NEAR_BP = 0.0005
HORIZONS = [200, 500, 1000, 2000, 5000, 10000, 30000, 60000, 120000]
PUBLIC = ["ret1m", "vol1m", "spreadBps", "ofi_1s", "ofi_30s", "bestImbalance",
          "nearImbalance", "lastPrint", "flowN_1s", "flowN_30s"]
K_WINDOWS_S = [1, 30]
OFI_LAG = {1: 10, 30: 300}          # grid steps per OFI window at 100ms
BATCH = 20000                        # snapshots per sparse product
BOUND_TOL = 1e-9                     # slack on the |share| <= 1 identity check
SEGMENTS = [("S4", "2026-07-10T00:00:00", "2026-07-15T08:52:50"),
            ("S5", "2026-07-15T09:00:00", "2026-07-16T13:58:52"),
            ("S6", "2026-07-16T14:00:00", "2026-07-16T18:06:14"),
            ("S7a", "2026-07-16T19:00:00", "2026-07-20T17:57:25"),
            ("S7b", "2026-07-20T18:00:00", "2026-07-20T20:57:56"),
            ("S7c", "2026-07-20T21:00:00", "2026-07-20T22:08:04"),
            ("S8", "2026-07-20T23:00:00", "2026-07-25T00:00:00"),
            ("S9", "2026-07-25T00:00:00", "2026-07-28T06:06:45"),
            ("S10", "2026-07-29T04:23:20", "2026-07-30T20:00:00"),
            ("S11", "2026-07-30T20:00:00", "2026-07-31T00:10:00")]

day = datetime.strptime(dayStr, "%Y%m%d")
dayEnd = day + timedelta(days=1)

# ---- cohorts: draw -1 is the real cohort, 0..199 the matched placebo draws
real = (pl.read_parquet(P2ROOT / "sets10" / f"{CUT}.parquet")
        .filter(pl.col("hot")).select("user").with_columns(draw=pl.lit(-1, dtype=pl.Int64)))
draws = pl.read_parquet(P2ROOT / "placebo_sets10" / f"{CUT}.parquet").select("draw", "user")
cohorts = pl.concat([real.select("draw", "user"), draws.select("draw", "user")])
users = cohorts["user"].unique().sort().to_list()
uIdx = {u: i for i, u in enumerate(users)}
drawIds = sorted(cohorts["draw"].unique().to_list())
dIdx = {d: i for i, d in enumerate(drawIds)}
nD, nU = len(drawIds), len(users)
rowsM = [dIdx[r["draw"]] for r in cohorts.iter_rows(named=True)]
colsM = [uIdx[r["user"]] for r in cohorts.iter_rows(named=True)]
M = sparse.csr_matrix((np.ones(len(rowsM), dtype=np.float32), (rowsM, colsM)), shape=(nD, nU))
print(f"{CUT} {coin} {dayStr}: {nD} cohorts, {nU} tracked wallets", flush=True)

# ---- 100ms grid and the public panel / targets it aligns to
pub = pl.read_parquet(P2ROOT / "public_v3" / f"{coin}_{dayStr}.parquet")
grid = pub.select("t").sort("t")
gridT = grid["t"].cast(pl.Int64).to_numpy()
nSnap = len(gridT)

# ---- best quotes and total top depth on the same grid
segFiles = sorted(glob.glob(str(BBO_ROOT / f"{dayStr}_seg*.parquet")))
bbo = (pl.concat([pl.read_parquet(f) for f in segFiles])
       .filter(pl.col("coin") == coin)
       .select("blockTime", "bidPx", "askPx", "bidDepthUsd", "askDepthUsd")
       .sort("blockTime")
       .rename({"blockTime": "t"}))
snap = grid.join_asof(bbo, on="t", strategy="backward")
snapBid = snap["bidPx"].to_numpy()
snapAsk = snap["askPx"].to_numpy()
snapAll = np.nan_to_num((snap["bidDepthUsd"] + snap["askDepthUsd"]).to_numpy())

# ---- wallet order tape: replay from each overlapping segment's start (warm-up) so that
# orders resting since earlier days are in the book before the day's snapshots begin.
segs = [(tag, datetime.fromisoformat(a), datetime.fromisoformat(b)) for tag, a, b in SEGMENTS
        if max(datetime.fromisoformat(a), day) < min(datetime.fromisoformat(b), dayEnd)]
if not segs:
    print("no segment covers this day", flush=True)
    sys.exit(0)
frames = []
for tag, segStart, segEnd in segs:
    hi = min(segEnd, dayEnd)
    tapeDays = [segStart + timedelta(days=i) for i in range((hi - segStart).days + 1)]
    for td in tapeDays:
        for f in sorted(glob.glob(str(TAPE / f"{td:%Y%m%d}_part*.parquet"))):
            frames.append(pl.scan_parquet(f).filter(pl.col("coin") == coin))
tape = (pl.concat(frames).collect()
        .with_columns(pl.col("blockTime").str.to_datetime(time_unit="ns"))
        .filter((pl.col("blockTime") >= min(s[1] for s in segs)) & (pl.col("blockTime") < dayEnd))
        .filter(pl.col("user").is_in(users))
        .unique(subset=["blockNumber", "user", "oid", "kind", "px", "sz"], keep="first")
        .sort("blockNumber"))
print(f"tape events (incl. warm-up): {tape.height:,}", flush=True)
evT = tape["blockTime"].cast(pl.Int64).to_numpy()
evUser = tape["user"].to_list()
evOid = tape["oid"].to_numpy()
evSide = tape["side"].to_list()
evPx = tape["px"].to_numpy()
evSz = tape["sz"].to_numpy()
evKind = tape["kind"].to_list()
del tape, frames

# ---- book state, wallet-attributed
books = {"B": {}, "A": {}}
sortedPx = {"B": [], "A": []}
orders = {}


def addOrder(side, px, u, usd):
    level = books[side].get(px)
    if level is None:
        level = books[side][px] = {}
        bisect.insort(sortedPx[side], px)
    level[u] = level.get(u, 0.0) + usd


def removeOrder(side, px, u, usd):
    level = books[side].get(px)
    if level is None:
        return
    rem = level.get(u, 0.0) - usd
    if rem > 1e-9:
        level[u] = rem
    else:
        level.pop(u, None)
    if not level:
        del books[side][px]
        i = bisect.bisect_left(sortedPx[side], px)
        if i < len(sortedPx[side]) and sortedPx[side][i] == px:
            sortedPx[side].pop(i)


# ---- per-draw depth series, filled batch by batch
out = {k: np.zeros((nSnap, nD), dtype=np.float32)
       for k in ("topBid", "topAsk", "nearBid", "nearAsk")}
buf = {k: ([], [], []) for k in out}          # (rowInBatch, walletIdx, value)
batchStart = 0


def flush(upTo):
    """Aggregate buffered snapshots to cohorts with one sparse product per column."""
    global batchStart, buf
    n = upTo - batchStart
    if n <= 0:
        return
    for k, (rr, cc, vv) in buf.items():
        if rr:
            D = sparse.csr_matrix((np.asarray(vv, dtype=np.float32),
                                   (np.asarray(cc), np.asarray(rr))), shape=(nU, n))
            out[k][batchStart:upTo, :] = (M @ D).toarray().T
    buf = {k: ([], [], []) for k in out}
    batchStart = upTo


def takeSnapshot(si):
    if not (np.isfinite(snapBid[si]) and np.isfinite(snapAsk[si])):
        return
    r = si - batchStart
    for side, bandLo, bandHi, best, topKey, nearKey in [
            ("B", snapBid[si] * (1 - NEAR_BP), snapBid[si], snapBid[si], "topBid", "nearBid"),
            ("A", snapAsk[si], snapAsk[si] * (1 + NEAR_BP), snapAsk[si], "topAsk", "nearAsk")]:
        pxList = sortedPx[side]
        for px in pxList[bisect.bisect_left(pxList, bandLo):
                         bisect.bisect_right(pxList, bandHi)]:
            atTop = px == best
            for u, usd in books[side][px].items():
                ui = uIdx[u]
                nb = buf[nearKey]
                nb[0].append(r); nb[1].append(ui); nb[2].append(usd)
                if atTop:
                    tb = buf[topKey]
                    tb[0].append(r); tb[1].append(ui); tb[2].append(usd)


snapIdx = 0
for i in range(len(evT)):
    while snapIdx < nSnap and gridT[snapIdx] <= evT[i]:
        takeSnapshot(snapIdx)
        snapIdx += 1
        if snapIdx - batchStart >= BATCH:
            flush(snapIdx)
    u, oid, kind = evUser[i], int(evOid[i]), evKind[i]
    key = (u, oid)
    if kind == "new":
        old = orders.pop(key, None)
        if old is not None:
            removeOrder(old[0], old[1], u, old[2])
        side, px = evSide[i], float(evPx[i])
        usd = float(evSz[i]) * px
        orders[key] = (side, px, usd)
        addOrder(side, px, u, usd)
    elif kind == "update":
        old = orders.get(key)
        if old is None:
            continue
        side, px, oldUsd = old
        newUsd = float(evSz[i]) * px
        removeOrder(side, px, u, oldUsd)
        addOrder(side, px, u, newUsd)
        orders[key] = (side, px, newUsd)
    else:
        old = orders.pop(key, None)
        if old is not None:
            removeOrder(old[0], old[1], u, old[2])
while snapIdx < nSnap:
    takeSnapshot(snapIdx)
    snapIdx += 1
    if snapIdx - batchStart >= BATCH:
        flush(snapIdx)
flush(nSnap)
print("depth series built", flush=True)

# ---- quote features per draw, s29 formulas on the 100ms grid
tb, ta = out["topBid"], out["topAsk"]
nb, na = out["nearBid"], out["nearAsk"]
den = tb + ta
qTop = np.where(den > 0, (tb - ta) / np.where(den > 0, den, 1), 0.0)
denN = nb + na
qNear = np.where(denN > 0, (nb - na) / np.where(denN > 0, denN, 1), 0.0)
allT = snapAll[:, None]
# the cohort is part of the book, so both features are shares bounded by 1; a near-empty top of
# book can print total depth below the cohort's own, so clamp the denominator to the numerator
# (|tb - ta| <= tb + ta, so the one clamp bounds share and contrib together)
allT = np.maximum(allT, den)
share = np.where(allT > 0, den / np.where(allT > 0, allT, 1), 0.0)
contrib = np.where(allT > 0, (tb - ta) / np.where(allT > 0, allT, 1), 0.0)
assert np.abs(share).max() <= 1 + BOUND_TOL and np.abs(contrib).max() <= 1 + BOUND_TOL, (
    f"{coin} {dayStr}: share bound violated, max|share| = {np.abs(share).max():.6f}, "
    f"max|contrib| = {np.abs(contrib).max():.6f}")


def ofi(lag):
    d = np.zeros_like(tb)
    d[lag:] = (tb[lag:] - tb[:-lag]) - (ta[lag:] - ta[:-lag])
    return d


ofi1, ofi30 = ofi(OFI_LAG[1]), ofi(OFI_LAG[30])

# ---- flow features per draw from the events tape
events = (pl.scan_parquet("/path/to/toxicity/part1/out/events_v2.parquet")
          .filter((pl.col("coin") == coin) & ~pl.col("isTwap") & ~pl.col("isLiquidation")
                  & (pl.col("eventTime") >= day - timedelta(minutes=10))
                  & (pl.col("eventTime") < dayEnd) & pl.col("user").is_in(users))
          .select("user", "eventTime", "q", "notional").collect())
evGrid = (events.with_columns(
    t=pl.col("eventTime").dt.truncate(f"{STEP_MS}ms").dt.offset_by(f"{STEP_MS}ms"),
    sn=pl.col("q") * pl.col("notional")))
gi = {int(t): k for k, t in enumerate(gridT)}
flowN = {w: np.zeros((nSnap, nD), dtype=np.float32) for w in K_WINDOWS_S}
flowB = {w: np.zeros((nSnap, nD), dtype=np.float32) for w in K_WINDOWS_S}
lastPrint = np.zeros((nSnap, nD), dtype=np.float32)
stepSn = np.zeros((nSnap, nD), dtype=np.float32)
stepNb = np.zeros((nSnap, nD), dtype=np.float32)
for r in evGrid.iter_rows(named=True):
    k = gi.get(int(r["t"].timestamp() * 1e9) if hasattr(r["t"], "timestamp") else int(r["t"]))
    if k is None:
        continue
    ui = uIdx.get(r["user"])
    if ui is None:
        continue
    memb = M[:, ui].toarray().ravel()
    stepSn[k] += memb * np.float32(r["sn"])
    stepNb[k] += memb * np.float32(np.sign(r["sn"]))
for w in K_WINDOWS_S:
    steps = w * 1000 // STEP_MS
    cs = np.cumsum(stepSn, axis=0)
    flowN[w] = cs - np.vstack([np.zeros((steps, nD), dtype=np.float32), cs[:-steps]])
    cb = np.cumsum(stepNb, axis=0)
    flowB[w] = cb - np.vstack([np.zeros((steps, nD), dtype=np.float32), cb[:-steps]])
nz = stepSn != 0
lastPrint = np.where(nz, stepSn, 0.0)
for k in range(1, nSnap):
    m = ~nz[k]
    lastPrint[k, m] = lastPrint[k - 1, m]
print("flow features built", flush=True)

# ---- grams, one per draw: the joint design would be 864k x 2,222 (~15 GB), but no
# cross-term between two different draws is ever used, so each draw gets its own
# [intercept, public(10), identity(11)] = 22-column gram instead.
need = PUBLIC + [f"y_{m}" for m in HORIZONS]
pubc = pub.with_columns([pl.col(c).cast(pl.Float64) for c in need])
keep = pl.all_horizontal([pl.col(c).is_finite() for c in need])
keepArr = pubc.select(keep.fill_null(False).alias("k"))["k"].to_numpy().astype(bool)
Xpub = np.column_stack([np.ones(nSnap)] + [pubc[c].to_numpy() for c in PUBLIC])[keepArr]
Y = np.column_stack([pubc[f"y_{m}"].to_numpy() for m in HORIZONS])[keepArr]
nKeep = Xpub.shape[0]
IDENT = ["hotPrint", "hotN_1s", "hotN_30s", "hotB_1s", "hotB_30s",
         "hotQTop", "hotQNear", "hotShare", "hotContrib", "hotOFI_1s", "hotOFI_30s"]
K = 11 + len(PUBLIC) + 1
XtX = np.zeros((nD, K, K))
Xty = np.zeros((nD, K, len(HORIZONS)))
colSums = np.zeros((nD, K))
for j in range(nD):
    ident = np.column_stack([
        lastPrint[:, j], flowN[1][:, j], flowN[30][:, j], flowB[1][:, j], flowB[30][:, j],
        qTop[:, j], qNear[:, j], share[:, j], contrib[:, j], ofi1[:, j], ofi30[:, j]
    ])[keepArr].astype(np.float64)
    Xj = np.hstack([Xpub, ident])
    XtX[j] = Xj.T @ Xj
    Xty[j] = Xj.T @ Y
    colSums[j] = Xj.sum(axis=0)
np.savez_compressed(OUTPUT / f"{coin}_{dayStr}.npz",
                    XtX=XtX, Xty=Xty, yty=(Y * Y).sum(axis=0), colSums=colSums,
                    n=nKeep, draws=np.array(drawIds),
                    columns=np.array(["intercept"] + PUBLIC + IDENT))
print(f"wrote per-draw grams: {nD} draws x {K} cols, {nKeep:,} rows", flush=True)
