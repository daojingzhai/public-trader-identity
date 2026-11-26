"""Symmetric decile table inputs: identical five variables per window (scoring July 1-10,
validation July 11-20) per frozen decile, plus validation active share."""
import json
from datetime import datetime
from pathlib import Path
import polars as pl

PART1 = Path("/path/to/toxicity/part1/out")
OUT = Path("/path/to/scratch/r732_part2")
COINS = ["BTC", "ETH", "SOL"]

scores = pl.read_parquet(OUT / "frozen_scores_3c.parquet").drop_nulls("alphaRaw")
scores = scores.with_columns(
    decile=(pl.col("alphaRaw").rank("ordinal") * 10 / (scores.height + 1)).ceil().cast(pl.Int8))
dmap = scores.select("user", "decile")

ev = (pl.scan_parquet(PART1 / "events_v2.parquet")
      .filter(~pl.col("isTwap") & ~pl.col("isLiquidation") & pl.col("coin").is_in(COINS)
              & (pl.col("eventTime") >= datetime(2026, 7, 1))
              & (pl.col("eventTime") < datetime(2026, 7, 21)))
      .select("user", "eventTime", "notional", "q", "mid_10000", "midPre")
      .collect()
      .with_columns(markout=pl.col("q") * (pl.col("mid_10000") - pl.col("midPre"))
                    / pl.col("midPre") * 1e4,
                    window=pl.when(pl.col("eventTime") < datetime(2026, 7, 11))
                             .then(pl.lit("score")).otherwise(pl.lit("valid")))
      .join(dmap, on="user", how="inner"))

out = {}
for win in ["score", "valid"]:
    sub = ev.filter((pl.col("window") == win) & pl.col("markout").is_finite())
    tot = sub["notional"].sum()
    g = (sub.group_by("decile").agg(
        wallets=pl.col("user").n_unique(),
        orders=pl.len(),
        markout=(pl.col("markout") * pl.col("notional")).sum() / pl.col("notional").sum(),
        medianOrder=pl.col("notional").median(),
        notional=pl.col("notional").sum())
        .with_columns(share=pl.col("notional") / tot)
        .sort("decile"))
    out[win] = g.to_dicts()
out["decileWallets"] = scores.group_by("decile").agg(n=pl.len()).sort("decile")["n"].to_list()
(OUT / "decile_table_3c.json").write_text(json.dumps(out, indent=1, default=float))
print("done", flush=True)
