"""e2_placebo_panels: identity panels for one batch of PLACEBO cohorts, then per-cohort grams.

Derived from b1_panels10 by substitution only -- the feature derivation below is the verified
production code, unchanged. Cohorts replace grid settings as "schemes", the tape root points at
the Path-A placebo replay, and the output is one 22-column gram per cohort
([intercept, public(10), identity(11)]) rather than a wide panel, since no cross-term between
two cohorts is ever used.

Usage: e2_placebo_panels.py <CUT> <BATCH> <COIN> <YYYYMMDD>
Output: r732_part2/placebo_grams_{CUT}/{coin}_{day}_b{BATCH}.npz"""

import glob
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

CUT, BATCH, coin, dayStr = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]

PART1 = Path("/path/to/toxicity/part1/out")
P2ROOT = Path(os.environ.get("R731_P2", "/path/to/scratch/r731_part2"))
QD = P2ROOT.parent / "r735_qd_placebo" / f"{CUT}_b{BATCH:02d}"
OUTPUT = P2ROOT / f"placebo_grams_{CUT}"
STEP_MS = 100
K_WINDOWS_S = [1, 30]
SETS10 = P2ROOT / "sets10"
BATCH_SIZE = 25


def cohortDefs(cut, batch):
    """Same batching as a1d_replay_placebo, so scheme names line up with the tape."""
    real = (pl.read_parquet(P2ROOT / "sets10" / f"{cut}.parquet")
            .filter(pl.col("hot")).select("user").with_columns(draw=pl.lit(-1, dtype=pl.Int64)))
    draws = pl.read_parquet(P2ROOT / "placebo_sets10" / f"{cut}.parquet").select("draw", "user")
    allDraws = [-1] + sorted(d for d in draws["draw"].unique().to_list())
    mine = allDraws[batch * BATCH_SIZE:(batch + 1) * BATCH_SIZE]
    out = []
    for d in mine:
        name = "creal" if d == -1 else f"c{d}"
        src = real if d == -1 else draws.filter(pl.col("draw") == d)
        out.append((name, src.select("user").with_columns(hot=pl.lit(True))))
    return out


day = datetime.strptime(dayStr, "%Y%m%d")
dayEnd = day + timedelta(days=1)
dayNum = day.day
OUTPUT.mkdir(parents=True, exist_ok=True)
stepsPerSec = 1000 // STEP_MS

grid = pl.DataFrame({"t": pl.datetime_range(day, dayEnd - timedelta(milliseconds=STEP_MS),
                                            timedelta(milliseconds=STEP_MS), eager=True)}
                    ).with_columns(pl.col("t").cast(pl.Datetime("ns")))
nGrid = grid.height

events = (pl.scan_parquet("/path/to/toxicity/part1/out/events_v2.parquet")
          .filter((pl.col("coin") == coin) & ~pl.col("isTwap") & ~pl.col("isLiquidation")
                  & (pl.col("eventTime") >= day - timedelta(minutes=10))
                  & (pl.col("eventTime") < dayEnd))
          .select("user", "eventTime", "q", "notional")
          .collect().sort("eventTime")
          .with_columns(signedNotional=pl.col("q") * pl.col("notional")))

# replay tape for this day (seam days may span multiple task dirs; windows are disjoint)
qdFiles = sorted(glob.glob(str(QD / f"task_*_D{dayNum}_*" / "quote_depth_seg*_part*.parquet")))
qd = (pl.concat([pl.read_parquet(f) for f in qdFiles])
      .filter(pl.col("coin") == coin)
      .sort("blockTime")) if qdFiles else None

# A replay task that died or was read mid-write yields a truncated tape, which would quietly
# smooth the book features instead of failing. Row COUNT cannot detect that: the engine emits
# only when the BBO moves or a tracked wallet's book moves, so a batch carrying less active
# cohorts legitimately emits far fewer rows over the same clock (batch 0, which holds the real
# cohort, runs ~950k rows against ~630k elsewhere) and backward join_asof makes the sampled
# features identical either way. Truncation shows up in the CLOCK, so gate on span and gaps.
GRID_TAPE = P2ROOT.parent / "r734_qd_grid"
SLACK_S = 5.0                                      # tolerance at each end of the span
# The gap bound is deliberately loose. Cohort sparsity widens ordinary gaps by seconds (a quiet
# SOL stretch runs 10s between emits in a thin batch against 4s in the dense grid tape), whereas
# the failure this guards against -- a directory read while the replay was still writing -- loses
# minutes to hours. The span check above already catches truncation at the end, so this only has
# to reject a large hole in the middle.
GAP_SLACK_S = 60.0
gridFiles = sorted(glob.glob(str(GRID_TAPE / f"task_*_D{dayNum}_*" /
                                 "quote_depth_seg*_part*.parquet")))


def maxGapS(times):
    """Largest spacing in a sorted timestamp series, in seconds."""
    return (times.sort().diff().drop_nulls().max() or timedelta(0)).total_seconds()


if qd is not None and gridFiles:
    ref = (pl.concat([pl.read_parquet(f, columns=["coin", "blockTime"]) for f in gridFiles])
           .filter(pl.col("coin") == coin))["blockTime"]
    lo, hi = qd["blockTime"].min(), qd["blockTime"].max()
    assert (lo - ref.min()).total_seconds() <= SLACK_S, (
        f"{coin} {dayStr} b{BATCH}: tape starts {lo} vs grid {ref.min()} -- replay truncated")
    assert (ref.max() - hi).total_seconds() <= SLACK_S, (
        f"{coin} {dayStr} b{BATCH}: tape ends {hi} vs grid {ref.max()} -- replay truncated")
    # Gate closures punch identical holes in every tape, so the limit is the reference tape's own
    # largest hole rather than an absolute number.
    gap, refGap = maxGapS(qd["blockTime"]), maxGapS(ref)
    assert gap <= refGap + GAP_SLACK_S, (
        f"{coin} {dayStr} b{BATCH}: {gap:.0f}s internal gap against {refGap:.0f}s in the grid "
        f"tape -- replay incomplete, refusing to build features")
    print(f"tape gate ok: span {lo}..{hi}, max gap {gap:.1f}s vs grid {refGap:.1f}s, "
          f"{qd.height:,} rows", flush=True)

panel = grid
for scheme, sets in cohortDefs(CUT, BATCH):
    static = True
    todays = sets
    hot = todays.select("user").unique()
    ev = events.join(hot, on="user", how="inner")
    bucket = (ev.with_columns(t=pl.col("eventTime").dt.truncate(f"{STEP_MS}ms"))
              .group_by("t").agg(
                  sn=pl.col("signedNotional").sum(),
                  lastHot=pl.col("signedNotional").last(),
                  nb=pl.col("user").filter(pl.col("q") > 0).n_unique(),
                  ns=pl.col("user").filter(pl.col("q") < 0).n_unique())
              .with_columns(t=pl.col("t").dt.offset_by(f"{STEP_MS}ms")))
    dfp = (grid.join(bucket, on="t", how="left")
           .with_columns(pl.col("sn").fill_null(0.0), pl.col("nb").fill_null(0),
                         pl.col("ns").fill_null(0))
           .with_columns(pl.col("lastHot").forward_fill().fill_null(0.0),
                         bnet=(pl.col("nb") - pl.col("ns")).cast(pl.Float64)))
    dfp = dfp.rename({"lastHot": f"{scheme}_hotPrint"})
    cols = [f"{scheme}_hotPrint"]
    for k in K_WINDOWS_S:
        dfp = dfp.with_columns(
            pl.col("sn").rolling_sum(window_size=k * stepsPerSec, min_samples=1)
            .alias(f"{scheme}_hotN_{k}s"),
            pl.col("bnet").rolling_sum(window_size=k * stepsPerSec, min_samples=1)
            .alias(f"{scheme}_hotB_{k}s"))
        cols += [f"{scheme}_hotN_{k}s", f"{scheme}_hotB_{k}s"]
    panel = panel.join(dfp.select(["t"] + cols), on="t", how="left")

    if qd is None:
        for c in ["hotQTop", "hotQNear", "hotShare", "hotContrib", "hotOFI_1s", "hotOFI_30s"]:
            panel = panel.with_columns(pl.lit(0.0).alias(f"{scheme}_{c}"))
        continue
    pre = f"{scheme}_w20"
    q = qd.select("blockTime", "bidDepthUsd", "askDepthUsd",
                  topBid=pl.col(f"{pre}TopBidUsd"), topAsk=pl.col(f"{pre}TopAskUsd"),
                  nearBid=pl.col(f"{pre}NearBidUsd"), nearAsk=pl.col(f"{pre}NearAskUsd"))
    q = q.with_columns(hotOfiEvent=(pl.col("topBid").diff().fill_null(0.0)
                                    - pl.col("topAsk").diff().fill_null(0.0)))
    # same clamp as b1_panels10: the cohort is part of the book, so both features are shares
    # bounded by 1; a near-empty top of book can print total depth below the cohort's own
    q = q.with_columns(bookDen=pl.max_horizontal(
        pl.col("bidDepthUsd") + pl.col("askDepthUsd"), pl.col("topBid") + pl.col("topAsk")))
    state = q.select(
        "blockTime",
        ((pl.col("topBid") - pl.col("topAsk")) / (pl.col("topBid") + pl.col("topAsk")))
        .fill_nan(0.0).alias(f"{scheme}_hotQTop"),
        ((pl.col("nearBid") - pl.col("nearAsk")) / (pl.col("nearBid") + pl.col("nearAsk")))
        .fill_nan(0.0).alias(f"{scheme}_hotQNear"),
        ((pl.col("topBid") + pl.col("topAsk")) / pl.col("bookDen"))
        .fill_nan(0.0).alias(f"{scheme}_hotShare"),
        ((pl.col("topBid") - pl.col("topAsk")) / pl.col("bookDen"))
        .fill_nan(0.0).alias(f"{scheme}_hotContrib"))
    panel = panel.join_asof(state.rename({"blockTime": "t"}), on="t", strategy="backward")
    for c in ["hotQTop", "hotQNear", "hotShare", "hotContrib"]:
        panel = panel.with_columns(pl.col(f"{scheme}_{c}").fill_null(0.0))
    ofiBucket = (q.with_columns(t=pl.col("blockTime").dt.truncate(f"{STEP_MS}ms"))
                 .group_by("t").agg(oe=pl.col("hotOfiEvent").sum())
                 .with_columns(t=pl.col("t").dt.offset_by(f"{STEP_MS}ms")))
    panel = (panel.join(ofiBucket, on="t", how="left")
             .with_columns(pl.col("oe").fill_null(0.0)))
    for k in K_WINDOWS_S:
        panel = panel.with_columns(
            pl.col("oe").rolling_sum(window_size=k * stepsPerSec, min_samples=1)
            .alias(f"{scheme}_hotOFI_{k}s"))
    panel = panel.drop("oe")

# guard the share bound so an underflowing denominator can never pass silently again
BOUND_TOL = 1e-9
shareCols = [c for c in panel.columns if c.endswith("_hotShare") or c.endswith("_hotContrib")]
worst = max(v or 0.0 for v in panel.select([pl.col(c).abs().max() for c in shareCols]).row(0))
assert worst <= 1 + BOUND_TOL, (f"{CUT} {coin} {dayStr} b{BATCH}: share bound violated, "
                                f"max|.| = {worst:.6f}")
print(f"share bound ok: max|hotShare|,|hotContrib| = {worst:.6f}", flush=True)

# ---- per-cohort grams: [intercept, public(10), identity(11)] each
import numpy as np

HORIZONS = [200, 500, 1000, 2000, 5000, 10000, 30000, 60000, 120000]
PUBLIC = ["ret1m", "vol1m", "spreadBps", "ofi_1s", "ofi_30s", "bestImbalance",
          "nearImbalance", "lastPrint", "flowN_1s", "flowN_30s"]
IDENT = ["hotPrint", "hotN_1s", "hotB_1s", "hotN_30s", "hotB_30s", "hotQTop", "hotQNear",
         "hotShare", "hotContrib", "hotOFI_1s", "hotOFI_30s"]
pub = pl.read_parquet(P2ROOT / "public_v3" / f"{coin}_{dayStr}.parquet")
joined = pub.join(panel, on="t", how="inner")
need = PUBLIC + [f"y_{m}" for m in HORIZONS]
joined = joined.with_columns([pl.col(c).cast(pl.Float64) for c in need])
keep = joined.select(
    pl.all_horizontal([pl.col(c).is_finite() for c in need]).fill_null(False).alias("k")
)["k"].to_numpy().astype(bool)
Xpub = np.column_stack([np.ones(joined.height)] + [joined[c].to_numpy() for c in PUBLIC])[keep]
Y = np.column_stack([joined[f"y_{m}"].to_numpy() for m in HORIZONS])[keep]
names = [s for s, _ in cohortDefs(CUT, BATCH)]
K = 1 + len(PUBLIC) + len(IDENT)
XtX = np.zeros((len(names), K, K)); Xty = np.zeros((len(names), K, len(HORIZONS)))
colSums = np.zeros((len(names), K))
for j, scheme in enumerate(names):
    cols = [f"{scheme}_{f}" for f in IDENT]
    ident = np.column_stack([joined[c].cast(pl.Float64).to_numpy() for c in cols])[keep]
    Xj = np.hstack([Xpub, np.nan_to_num(ident)])
    XtX[j] = Xj.T @ Xj; Xty[j] = Xj.T @ Y; colSums[j] = Xj.sum(axis=0)
OUTPUT.mkdir(parents=True, exist_ok=True)
np.savez_compressed(OUTPUT / f"{coin}_{dayStr}_b{BATCH:02d}.npz",
                    XtX=XtX, Xty=Xty, yty=(Y * Y).sum(axis=0), colSums=colSums,
                    n=int(keep.sum()), cohorts=np.array(names),
                    columns=np.array(["intercept"] + PUBLIC + IDENT))
print(f"wrote grams: {len(names)} cohorts x {K} cols, {int(keep.sum()):,} rows", flush=True)
print(coin, dayStr, panel.height, "rows,", len(panel.columns), "cols")
