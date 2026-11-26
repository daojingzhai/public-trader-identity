"""Cont (peer-adjusted contemporaneous) wallet scores on the 3-coin purist universe.

Per order j: benchmark = notional-weighted mean 10s markout of OTHER wallets' orders in the
same (coin, one-minute window); the wallet's Cont score = notional-weighted mean of
(markout_j - benchmark_j). Raw and Cont are averaged over the SAME universe (orders with at
least one peer in the minute). Frozen window July 1-10 (>=100 qualifying orders) and rolling
10-day windows with scoreDay 20..29 (serving eval days 21..30).
Output: r732_part2/cont_scores/{frozen.parquet, rolling_D{day}.parquet}
"""
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

PART1 = Path("/path/to/toxicity/part1/out")
OUT = Path("/path/to/scratch/r732_part2/cont_scores")
COINS = ["BTC", "ETH", "SOL"]
MIN_EVENTS = 100
OUT.mkdir(exist_ok=True)

events = (pl.scan_parquet(PART1 / "events_v2.parquet")
          .filter(~pl.col("isTwap") & ~pl.col("isLiquidation") & pl.col("coin").is_in(COINS)
                  & pl.col("midPre").is_not_null() & pl.col("mid_10000").is_not_null())
          .select("user", "coin", "eventTime", "notional", "q", "mid_10000", "midPre")
          .collect()
          .with_columns(markout=pl.col("q") * (pl.col("mid_10000") - pl.col("midPre"))
                        / pl.col("midPre") * 1e4,
                        minute=pl.col("eventTime").dt.truncate("1m")))

# per (coin, minute): totals for leave-one-wallet-out benchmark
cellTot = events.group_by("coin", "minute").agg(
    cellN=pl.col("notional").sum(),
    cellNM=(pl.col("markout") * pl.col("notional")).sum())
userCell = events.group_by("coin", "minute", "user").agg(
    uN=pl.col("notional").sum(),
    uNM=(pl.col("markout") * pl.col("notional")).sum())
ev = (events.join(cellTot, on=["coin", "minute"])
      .join(userCell, on=["coin", "minute", "user"])
      .with_columns(peerN=pl.col("cellN") - pl.col("uN"),
                    peerNM=pl.col("cellNM") - pl.col("uNM"))
      .filter(pl.col("peerN") > 0)
      .with_columns(excess=pl.col("markout") - pl.col("peerNM") / pl.col("peerN")))


def score(lo: datetime, hi: datetime) -> pl.DataFrame:
    w = ev.filter((pl.col("eventTime") >= lo) & (pl.col("eventTime") < hi))
    return (w.group_by("user")
            .agg(alphaRaw=(pl.col("markout") * pl.col("notional")).sum() / pl.col("notional").sum(),
                 alphaCont=(pl.col("excess") * pl.col("notional")).sum() / pl.col("notional").sum(),
                 nEvents=pl.len(), notional=pl.col("notional").sum())
            .filter(pl.col("nEvents") >= MIN_EVENTS))


score(datetime(2026, 7, 1), datetime(2026, 7, 11)).write_parquet(OUT / "frozen.parquet")
print("frozen done", flush=True)
for day in range(20, 30):  # scoreDay D serves eval day D+1
    hi = datetime(2026, 7, day + 1)
    score(hi - timedelta(days=10), hi).write_parquet(OUT / f"rolling_D{day}.parquet")
    print("rolling", day, flush=True)
