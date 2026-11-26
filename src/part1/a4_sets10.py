"""Ten hot-set membership files for the grid, in the sets_3c schema (user, score, hot[, day]).

Settings: {raw, cont} x {frozen, rolling} x {D10, D20} = 8, plus raw-frozen-D10 ex-top5 and
ex-top10 (largest by scoring-window notional within the D10 cohort). Static sets have no day
column; rolling sets carry day = eval day they serve (21..30).
Output: r732_part2/sets10/{name}.parquet, name in
  rawFrozenD10, rawFrozenD20, contFrozenD10, contFrozenD20,
  rawRollD10, rawRollD20, contRollD10, contRollD20, rawFrozenD10ex5, rawFrozenD10ex10
"""
from pathlib import Path

import polars as pl

SRC = Path("/path/to/scratch/r732_part2/cont_scores")
OUT = Path("/path/to/scratch/r732_part2/sets10")
OUT.mkdir(exist_ok=True)


def cut(df: pl.DataFrame, col: str, share: float) -> pl.DataFrame:
    n = round(share * df.height)
    return df.with_columns(hot=pl.col(col).rank("ordinal", descending=True) <= n)


froz = pl.read_parquet(SRC / "frozen.parquet")
for col, tag in [("alphaRaw", "raw"), ("alphaCont", "cont")]:
    for share, cutTag in [(0.10, "D10"), (0.20, "D20")]:
        cut(froz, col, share).rename({col: "score"}).select("user", "score", "notional", "hot") \
            .write_parquet(OUT / f"{tag}Frozen{cutTag}.parquet")

# leave-outs from the raw-frozen D10 cohort, ranked by scoring-window notional
base = cut(froz, "alphaRaw", 0.10)
hot = base.filter(pl.col("hot")).sort("notional", descending=True)
for k in (5, 10):
    drop = hot.head(k)["user"]
    base.with_columns(hot=pl.col("hot") & ~pl.col("user").is_in(drop.implode())) \
        .rename({"alphaRaw": "score"}).select("user", "score", "notional", "hot") \
        .write_parquet(OUT / f"rawFrozenD10ex{k}.parquet")

# rolling: day D serves eval day D+1; sets file carries the SERVED day
for col, tag in [("alphaRaw", "raw"), ("alphaCont", "cont")]:
    for share, cutTag in [(0.10, "D10"), (0.20, "D20")]:
        parts = []
        for day in range(20, 30):
            r = pl.read_parquet(SRC / f"rolling_D{day}.parquet")
            parts.append(cut(r, col, share).rename({col: "score"})
                         .select("user", "score", "notional", "hot")
                         .with_columns(day=pl.lit(day + 1)))
        pl.concat(parts).write_parquet(OUT / f"{tag}Roll{cutTag}.parquet")
print("sets10 done")
