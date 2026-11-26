"""Part 2 S3 with a feature embargo: public panel + targets for ONE coin-day (referee check).

Identical to s12_v3 except that every public feature is delayed by EMBARGO_MS (env, default 0,
so the script is a bit-for-bit no-op at zero): bucketed/rolling features are shifted forward by
STEP_MS + EMBARGO_MS instead of STEP_MS, and the as-of joined book state is matched against
t - EMBARGO_MS. The TARGET is untouched: y still uses the mid as of the grid stamp t, taken from
a second, unlagged as-of join.

Usage: s12_v3_embargo.py <COIN> <YYYYMMDD>
P1 features: best imbalance, spread, 1m return, 1m volatility, OFI sums; signed count/notional
rolling sums over {1,5,30}s and exponentially decayed signed notional (half-lives {1,10}s).
P2 features: banded USD depth (bid/ask/imbalance), latest signed print, sweep depth
(fills/order), directional run length, inter-arrival time, two predeclared interactions.
Targets: y(Delta) = 1e4*(mid_{t+Delta}-mid_t)/mid_t for Delta in {0.2,...,60}s, null across the
UTC-day boundary (raw, unwinsorized; the winsorized arm clips in the Gram stage with FIT bounds).
State carries in from the previous day's tape; flow lookback reads 10 minutes before midnight.
"""
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

PART1 = Path("/path/to/toxicity/part1/out")
OUTPUT = Path(os.environ.get("R731_P2", "/path/to/scratch/r731_part2")) / "public_v3"
STEP_MS = 100
EMBARGO_MS = int(os.environ.get("EMBARGO_MS", "0"))   # feature-side delay; 0 == committed build
FEATURE_LAG_MS = STEP_MS + EMBARGO_MS                 # bucket [t, t+STEP) becomes visible at t+LAG
K_WINDOWS_S = [1, 5, 30]
DECAY_HALFLIVES_S = [1.0, 10.0]
HORIZON_STEPS = {200: 2, 500: 5, 1000: 10, 2000: 20, 5000: 50, 10000: 100, 30000: 300, 60000: 600, 120000: 1200}

coin, dayStr = sys.argv[1], sys.argv[2]
day = datetime.strptime(dayStr, "%Y%m%d")
dayEnd = day + timedelta(days=1)
OUTPUT.mkdir(parents=True, exist_ok=True)

# ---- block-level state (with previous-day carry-in), snapped to the grid
state = (pl.scan_parquet(str(PART1 / "bbo_depth_v3" / "202607*_seg*.parquet"))
         .filter((pl.col("coin") == coin)
                 & (pl.col("blockTime") >= day - timedelta(days=1))
                 & (pl.col("blockTime") < dayEnd))
         .select("blockTime", "bidPx", "askPx", "bidSz", "askSz", "mid", "spread",
                 "bidDepthUsd", "askDepthUsd", "imbalance", "nearImbalance")
         .collect().sort("blockTime"))

# OFI per block transition (Cont-Kukanov-Stoikov), then bucketed to the grid
prev = state.shift(1)
ofi = ((state["bidPx"] >= prev["bidPx"]).cast(pl.Float64) * state["bidSz"]
       - (state["bidPx"] <= prev["bidPx"]).cast(pl.Float64) * prev["bidSz"]
       - (state["askPx"] <= prev["askPx"]).cast(pl.Float64) * state["askSz"]
       + (state["askPx"] >= prev["askPx"]).cast(pl.Float64) * prev["askSz"])
state = state.with_columns(ofiEvent=ofi.fill_null(0.0))

grid = pl.DataFrame({"t": pl.datetime_range(day, dayEnd - timedelta(milliseconds=STEP_MS),
                                            timedelta(milliseconds=STEP_MS), eager=True)}).with_columns(pl.col("t").cast(pl.Datetime("ns")))
stateT = state.rename({"blockTime": "t"})
# feature side: as-of join against t - EMBARGO_MS (state stamps pushed forward, matched backward)
panel = grid.join_asof(stateT.with_columns(t=pl.col("t").dt.offset_by(f"{EMBARGO_MS}ms")),
                       on="t", strategy="backward")
# target side: unlagged as-of join, so y is still the forward return from the grid stamp t
midTarget = (grid.join_asof(stateT.select("t", "mid"), on="t", strategy="backward")["mid"]
             .to_numpy().astype(float))

nGrid = panel.height
stepsPerSec = 1000 // STEP_MS

# OFI bucket sums on the grid, then rolling window sums
ofiBucket = (state.filter(pl.col("blockTime") >= day)
             .with_columns(t=pl.col("blockTime").dt.truncate(f"{STEP_MS}ms"))
             .group_by("t").agg(ofiSum=pl.col("ofiEvent").sum())
             .with_columns(t=pl.col("t").dt.offset_by(f"{FEATURE_LAG_MS}ms")))
panel = panel.join(ofiBucket, on="t", how="left").with_columns(pl.col("ofiSum").fill_null(0.0))
for k in K_WINDOWS_S:
    panel = panel.with_columns(
        pl.col("ofiSum").rolling_sum(window_size=k * stepsPerSec, min_samples=1)
        .alias(f"ofi_{k}s"))

# ---- flow and print features from taker events (10-minute pre-midnight lookback)
events = (pl.scan_parquet("/path/to/toxicity/part1/out/events_v2.parquet")
          .filter((pl.col("coin") == coin) & ~pl.col("isTwap") & ~pl.col("isLiquidation")
                  & (pl.col("eventTime") >= day - timedelta(minutes=10))
                  & (pl.col("eventTime") < dayEnd))
          .select("eventTime", "q", "notional", "nFills")
          .collect().sort("eventTime")
          .with_columns(signedNotional=pl.col("q") * pl.col("notional")))
events = events.with_columns(
    runLen=pl.int_range(pl.len()).over((pl.col("q") != pl.col("q").shift(1))
                                       .cast(pl.Int32).fill_null(1).cum_sum()) + 1)
bucket = (events.with_columns(t=pl.col("eventTime").dt.truncate(f"{STEP_MS}ms"))
          .group_by("t").agg(
              sn=pl.col("signedNotional").sum(), sc=pl.col("q").sum(), n=pl.len(),
              lastPrint=pl.col("signedNotional").last(), lastSweep=pl.col("nFills").last(),
              lastRun=pl.col("runLen").last(), lastTime=pl.col("eventTime").last())
          .with_columns(t=pl.col("t").dt.offset_by(f"{FEATURE_LAG_MS}ms")))
panel = (panel.join(bucket, on="t", how="left")
         .with_columns(pl.col("sn").fill_null(0.0), pl.col("sc").fill_null(0),
                       pl.col("n").fill_null(0))
         .with_columns(pl.col("lastPrint").forward_fill(), pl.col("lastSweep").forward_fill(),
                       pl.col("lastRun").forward_fill(), pl.col("lastTime").forward_fill()))
for k in K_WINDOWS_S:
    panel = panel.with_columns(
        pl.col("sn").rolling_sum(window_size=k * stepsPerSec, min_samples=1).alias(f"flowN_{k}s"),
        pl.col("sc").rolling_sum(window_size=k * stepsPerSec, min_samples=1).alias(f"flowC_{k}s"))

# exponentially decayed signed notional via scalar recursion
snArr = panel["sn"].to_numpy()
for h in DECAY_HALFLIVES_S:
    lam = 0.5 ** (STEP_MS / 1000.0 / h)
    out = np.empty(nGrid)
    acc = 0.0
    for i in range(nGrid):
        acc = acc * lam + snArr[i]
        out[i] = acc
    panel = panel.with_columns(pl.Series(f"flowDecay_{h:g}s", out))

# ---- derived state features, interactions, targets
midArr = panel["mid"].to_numpy().astype(float)
ret1s = np.full(nGrid, np.nan)
ret1s[stepsPerSec:] = (midArr[stepsPerSec:] - midArr[:-stepsPerSec]) / midArr[:-stepsPerSec] * 1e4
panel = panel.with_columns(pl.Series("ret1s", ret1s))
panel = panel.with_columns(
    bestImbalance=((pl.col("bidSz") - pl.col("askSz"))
                   / (pl.col("bidSz") + pl.col("askSz"))).fill_nan(0.0),
    spreadBps=(pl.col("spread") / pl.col("mid") * 1e4),
    ret1m=(pl.col("mid") / pl.col("mid").shift(60 * stepsPerSec) - 1) * 1e4,
    vol1m=pl.col("ret1s").rolling_std(window_size=60 * stepsPerSec, min_samples=30),
    bandImbalance=((pl.col("bidDepthUsd") - pl.col("askDepthUsd"))
                   / (pl.col("bidDepthUsd") + pl.col("askDepthUsd"))).fill_nan(0.0),
    interArrival=(pl.col("t") - pl.col("lastTime")).dt.total_milliseconds() / 1000.0,
    ixFlowDepth=pl.col("flowN_1s") / (pl.col("bidDepthUsd") + pl.col("askDepthUsd") + 1.0),
    nearImbalance=pl.col("nearImbalance").fill_nan(0.0).fill_null(0.0),
)
panel = panel.with_columns(ixImbSpread=pl.col("bestImbalance") * pl.col("spreadBps"))
for ms, k in HORIZON_STEPS.items():
    y = np.full(nGrid, np.nan)
    y[:-k] = (midTarget[k:] - midTarget[:-k]) / midTarget[:-k] * 1e4
    panel = panel.with_columns(pl.Series(f"y_{ms}", y))

KEEP = (["t", "mid", "bestImbalance", "spreadBps", "ret1m", "vol1m", "ret1s"]
        + [f"ofi_{k}s" for k in K_WINDOWS_S]
        + [f"flowN_{k}s" for k in K_WINDOWS_S] + [f"flowC_{k}s" for k in K_WINDOWS_S]
        + [f"flowDecay_{h:g}s" for h in DECAY_HALFLIVES_S]
        + ["bidDepthUsd", "askDepthUsd", "bandImbalance", "nearImbalance", "lastPrint", "lastSweep",
           "lastRun", "interArrival", "ixFlowDepth", "ixImbSpread"]
        + [f"y_{ms}" for ms in HORIZON_STEPS])
panel.select(KEEP).write_parquet(OUTPUT / f"{coin}_{dayStr}.parquet")
print(coin, dayStr, panel.height, "rows written")
