"""b1_panels10: ONE-PASS identity panels for all 10 grid settings (generalized s20_3c).
Usage: b1_panels10.py <COIN> <YYYYMMDD>. Output: r732_part2/identity10/{coin}_{day}.parquet
with columns {setting}_hot* for each of the 10 settings."""

import glob
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

PART1 = Path("/path/to/toxicity/part1/out")
P2ROOT = Path(os.environ.get("R731_P2", "/path/to/scratch/r731_part2"))
QD = P2ROOT.parent / "r734_qd_grid"
OUTPUT = P2ROOT / "identity10"
STEP_MS = 100
K_WINDOWS_S = [1, 30]
BOUND_TOL = 1e-9                      # slack on the |share| <= 1 identity check
SETS10 = P2ROOT / "sets10"
DEFS = [("rawFrozenD10", "rawFrozenD10.parquet", True),
        ("rawFrozenD20", "rawFrozenD20.parquet", True),
        ("contFrozenD10", "contFrozenD10.parquet", True),
        ("contFrozenD20", "contFrozenD20.parquet", True),
        ("rawRollD10", "rawRollD10.parquet", False),
        ("rawRollD20", "rawRollD20.parquet", False),
        ("contRollD10", "contRollD10.parquet", False),
        ("contRollD20", "contRollD20.parquet", False),
        ("rawFrozenD10ex5", "rawFrozenD10ex5.parquet", True),
        ("rawFrozenD10ex10", "rawFrozenD10ex10.parquet", True)]

coin, dayStr = sys.argv[1], sys.argv[2]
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

panel = grid
for scheme, fname, static in DEFS:
    sets = pl.read_parquet(SETS10 / fname).filter(pl.col("hot"))
    todays = sets if static else sets.filter(pl.col("day") == dayNum)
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
    # The cohort is part of the book, so hotShare and hotContrib are shares bounded by 1. The
    # book-depth denominator can momentarily print below the cohort's own touch depth (a
    # near-empty top of book), which sent the "share" into the hundreds; clamp it to at least
    # the cohort total, which bounds both features at once since |tb - ta| <= tb + ta.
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
shareCols = [c for c in panel.columns if c.endswith("_hotShare") or c.endswith("_hotContrib")]
worst = max(v or 0.0 for v in panel.select([pl.col(c).abs().max() for c in shareCols]).row(0))
assert worst <= 1 + BOUND_TOL, f"{coin} {dayStr}: share bound violated, max|.| = {worst:.6f}"
print(f"share bound ok: max|hotShare|,|hotContrib| = {worst:.6f}")

panel.write_parquet(OUTPUT / f"{coin}_{dayStr}.parquet")
print(coin, dayStr, panel.height, "rows,", len(panel.columns), "cols")
