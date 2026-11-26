"""Figure 1 + Table 1 data, both winsorization arms (3-coin BTC/ETH/SOL variant, r732).

Per SETTINGS decisions and Daojing's 2026-07-31 instructions:
  - RELAXED universe: raw score on ALL clean events (no vol60/cell requirement, matching
    rolling_identity.py); cell score on the celled subset (vol60 + computable LOO cellBench).
  - Figure 1: raw + cell persistence, July 1-10 score vs July 11-20 score, 20 equal-count bins.
  - Table 1: two panels (deciles by frozen raw score / by frozen cell score); columns merge the
    old portrait table (fee, rejected IOC, fills/order, opening, maker share, median order) with
    the old fee-net table (wallets, EVAL orders, markout, fee-net realized half-spread).
    Portrait characteristics use SCORE-window activity; outcome columns use EVAL July 17-24.
  - Arm "nowinsor" is the paper's primary; "winsor" (0.5/99.5 in-window clip) runs in parallel.
"""
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

PART1 = Path("/path/to/toxicity/part1/out")
OUTPUT = Path("/path/to/scratch/r732_part2/part1_3c")
ARMS = ["nowinsor", "winsor"]
MIN_EVENTS = 100
MIN_CELL = 5
WINSOR_SHARE = 0.005
END_PURGE = timedelta(minutes=5)
FROZEN_LO, FROZEN_HI = datetime(2026, 7, 1), datetime(2026, 7, 11) - END_PURGE
W1_LO, W1_HI = datetime(2026, 7, 1), datetime(2026, 7, 11)
W2_LO, W2_HI = datetime(2026, 7, 11), datetime(2026, 7, 21)
VALID_LO, VALID_HI = datetime(2026, 7, 11), datetime(2026, 7, 21)
N_BINS = 20
CELL_COLS = ["coin", "hourBucket", "volT", "sprT", "sizeT"]


def nwMean(value: str) -> pl.Expr:
    return (pl.col(value) * pl.col("notional")).sum() / pl.col("notional").sum()


def loadClean() -> pl.DataFrame:
    """Clean taker events; raw 10s markout and raw fee-net half-spread recomputed from mids."""
    return (
        pl.read_parquet(PART1 / "events_v2.parquet", columns=[
            "user", "coin", "eventTime", "notional", "q", "px", "mid_10000", "midPre",
            "isTwap", "isLiquidation", "vol60", "spreadBps", "feeBps", "takerFee", "nFills",
            "startPosition", "sz",
        ])
        .filter(pl.col("coin").is_in(["BTC", "ETH", "SOL"])
                & ~pl.col("isTwap") & ~pl.col("isLiquidation")
                & pl.col("midPre").is_not_null() & pl.col("mid_10000").is_not_null())
        .with_columns(
            rawImpact=pl.col("q") * (pl.col("mid_10000") - pl.col("midPre")) / pl.col("midPre") * 1e4,
            srealNetRaw=pl.col("q") * (pl.col("px") - pl.col("mid_10000")) / pl.col("midPre") * 1e4
                        - pl.col("feeBps"),
            hourBucket=pl.col("eventTime").dt.hour() // 3,
            opening=(pl.col("q") * pl.col("startPosition") >= 0),
            takerFeeBps=pl.col("takerFee") / pl.col("notional") * 1e4,
        )
    )


def inWindow(df: pl.DataFrame, lo: datetime, hi: datetime) -> pl.DataFrame:
    return df.filter((pl.col("eventTime") >= lo) & (pl.col("eventTime") < hi))


def armImpact(window: pl.DataFrame, arm: str) -> pl.DataFrame:
    if arm == "nowinsor":
        return window.with_columns(A=pl.col("rawImpact"))
    bounds = window.group_by("coin").agg(
        lower=pl.col("rawImpact").quantile(WINSOR_SHARE),
        upper=pl.col("rawImpact").quantile(1 - WINSOR_SHARE))
    return window.join(bounds, on="coin").with_columns(
        A=pl.col("rawImpact").clip("lower", "upper")).drop("lower", "upper")


def rawScores(window: pl.DataFrame, arm: str) -> pl.DataFrame:
    """Full-universe raw score (relaxed: no cell requirement)."""
    return (armImpact(window, arm).group_by("user")
            .agg(alphaRaw=nwMean("A"), nEvents=pl.len())
            .filter(pl.col("nEvents") >= MIN_EVENTS))


def breaks(window: pl.DataFrame) -> pl.DataFrame:
    return window.group_by("coin").agg(
        v1=pl.col("vol60").quantile(1 / 3), v2=pl.col("vol60").quantile(2 / 3),
        s1=pl.col("notional").quantile(1 / 3), s2=pl.col("notional").quantile(2 / 3),
        p1=pl.col("spreadBps").quantile(1 / 3), p2=pl.col("spreadBps").quantile(2 / 3))


def cellScores(window: pl.DataFrame, arm: str) -> pl.DataFrame:
    """Cell score on the celled subset: LOO cell mean, coarse coin x 3h fallback."""
    df = armImpact(window.filter(pl.col("vol60").is_not_null()), arm)
    df = df.join(breaks(df), on="coin").with_columns(
        volT=pl.when(pl.col("vol60") <= pl.col("v1")).then(0)
             .when(pl.col("vol60") <= pl.col("v2")).then(1).otherwise(2),
        sizeT=pl.when(pl.col("notional") <= pl.col("s1")).then(0)
              .when(pl.col("notional") <= pl.col("s2")).then(1).otherwise(2),
        sprT=pl.when(pl.col("coin") == "BTC").then(0)
             .when(pl.col("spreadBps") <= pl.col("p1")).then(1)
             .when(pl.col("spreadBps") <= pl.col("p2")).then(2).otherwise(3),
    ).with_columns(
        cell=pl.concat_str(CELL_COLS, separator="_"),
        coarse=pl.concat_str(["coin", "hourBucket"], separator="_"))
    fine = df.group_by("cell").agg(wSum=(pl.col("A") * pl.col("notional")).sum(),
                                   wTot=pl.col("notional").sum(), n=pl.len())
    co = df.group_by("coarse").agg(cwSum=(pl.col("A") * pl.col("notional")).sum(),
                                   cwTot=pl.col("notional").sum(), cn=pl.len())
    own = df.group_by("user", "cell").agg(oSum=(pl.col("A") * pl.col("notional")).sum(),
                                          oW=pl.col("notional").sum(), oN=pl.len())
    cown = df.group_by("user", "coarse").agg(coSum=(pl.col("A") * pl.col("notional")).sum(),
                                             coW=pl.col("notional").sum(), coN=pl.len())
    benched = (df.join(fine, on="cell").join(co, on="coarse")
               .join(own, on=["user", "cell"]).join(cown, on=["user", "coarse"])
               .with_columns(
                   _cm=pl.when(pl.col("n") - pl.col("oN") >= MIN_CELL)
                       .then((pl.col("wSum") - pl.col("oSum")) / (pl.col("wTot") - pl.col("oW"))),
                   _co=pl.when(pl.col("cn") - pl.col("coN") >= MIN_CELL)
                       .then((pl.col("cwSum") - pl.col("coSum")) / (pl.col("cwTot") - pl.col("coW"))))
               .with_columns(cellBench=pl.coalesce("_cm", "_co"))
               .filter(pl.col("cellBench").is_not_null()))
    return (benched.with_columns(rCell=pl.col("A") - pl.col("cellBench"))
            .group_by("user").agg(alphaCell=nwMean("rCell"), nEvents=pl.len())
            .filter(pl.col("nEvents") >= MIN_EVENTS))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def persistenceBins(w1: pl.DataFrame, w2: pl.DataFrame, col: str) -> tuple[pl.DataFrame, dict]:
    """20 equal-count bins of window-1 score vs window-2 mean with 95% CI."""
    j = w1.select("user", col).join(w2.select("user", col), on="user", suffix="_2")
    j = j.with_columns(bin=(pl.col(col).rank("ordinal") * N_BINS / (j.height + 1)).ceil().cast(pl.Int8))
    bins = (j.group_by("bin").agg(
        score1=pl.col(col).mean(), score2=pl.col(f"{col}_2").mean(),
        sd2=pl.col(f"{col}_2").std(), n=pl.len())
        .with_columns(ci95=1.96 * pl.col("sd2") / pl.col("n").sqrt())
        .sort("bin"))
    stats = {"score": col, "wallets": j.height,
             "spearman": spearman(j[col].to_numpy(), j[f"{col}_2"].to_numpy())}
    return bins, stats


def walletPortrait(clean: pl.DataFrame, fills: pl.DataFrame, ioc: pl.DataFrame) -> pl.DataFrame:
    """Score-window per-wallet characteristics for the portrait columns."""
    score = inWindow(clean, FROZEN_LO, FROZEN_HI)
    taker = score.group_by("user").agg(
        feeRate=nwMean("takerFeeBps"), fillsPerOrder=pl.col("nFills").mean(),
        openingShare=(pl.col("opening") * pl.col("notional")).sum() / pl.col("notional").sum(),
        medianOrder=pl.col("notional").median(),
        takerNotional=pl.col("notional").sum())
    maker = fills.group_by("user").agg(makerNotional=pl.col("makerNotional").sum())
    # lost-race share: rejected IOCs / (rejected IOCs + filled aggressive orders), both Jul 18-24
    # (the ioc7d artifact's window; the true IOC-order denominator would need an os-tape re-scan)
    aggLate = (inWindow(clean, datetime(2026, 7, 18), datetime(2026, 7, 25))
               .group_by("user").agg(aggOrders=pl.len()))
    lostRace = (ioc.join(aggLate, on="user", how="left")
                .with_columns(iocRejShare=pl.col("iocRejected")
                              / (pl.col("iocRejected") + pl.col("aggOrders").fill_null(0)))
                .select("user", "iocRejShare"))
    return (taker.join(maker, on="user", how="left")
            .with_columns(makerShare=pl.col("makerNotional").fill_null(0.0)
                          / (pl.col("makerNotional").fill_null(0.0) + pl.col("takerNotional")))
            .join(lostRace, on="user", how="left"))


def panel(scores: pl.DataFrame, col: str, clean: pl.DataFrame, portrait: pl.DataFrame,
          arm: str) -> pl.DataFrame:
    """One Table-1 panel: deciles of the frozen score, portrait + EVAL outcome columns."""
    deciles = scores.with_columns(
        decile=(pl.col(col).rank("ordinal") * 10 / (scores.height + 1)).ceil().cast(pl.Int8))
    validEvents = inWindow(clean, VALID_LO, VALID_HI).join(
        deciles.select("user", "decile"), on="user", how="inner")
    # Fama-MacBeth across the ten validation days: point = mean of daily nw means, 95% CI
    daily = (validEvents.with_columns(d=pl.col("eventTime").dt.day())
             .group_by("decile", "d").agg(m=nwMean("rawImpact")))
    outcomes = daily.group_by("decile").agg(
        markout10Bps=pl.col("m").mean(),
        ci95=1.96 * pl.col("m").std() / pl.col("m").count().sqrt(),
    ).join(validEvents.group_by("decile").agg(
        orders=pl.len(), feeNetRspreadBps=nwMean("srealNetRaw")), on="decile")
    chars = (deciles.join(portrait, on="user", how="left").group_by("decile").agg(
        wallets=pl.len(), feeBps=pl.col("feeRate").median(),
        iocRejPct=pl.col("iocRejShare").median() * 100,
        fillsPerOrder=pl.col("fillsPerOrder").median(),
        openingPct=pl.col("openingShare").median() * 100,
        makerPct=pl.col("makerShare").median() * 100,
        medianOrderUsd=pl.col("medianOrder").median()))
    return (chars.join(outcomes, on="decile", how="left").sort("decile")
            .with_columns(panel=pl.lit(col), arm=pl.lit(arm)))


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    clean = loadClean()
    fillFiles = sorted((PART1 / "fills").glob("2026070*.parquet"))[:10]
    fills = pl.concat([
        pl.read_parquet(f, columns=["user", "px", "sz", "crossed"])
        .filter(~pl.col("crossed"))
        .with_columns(makerNotional=pl.col("px") * pl.col("sz"))
        .group_by("user").agg(makerNotional=pl.col("makerNotional").sum())
        for f in fillFiles])
    ioc = pl.read_parquet(PART1 / "ioc7d.parquet")
    portrait = walletPortrait(clean, fills, ioc)

    report = {"persistence": [], "frozen": {}}
    for arm in ARMS:
        armDir = OUTPUT / arm
        armDir.mkdir(exist_ok=True)
        frozenRaw = rawScores(inWindow(clean, FROZEN_LO, FROZEN_HI), arm)
        frozenCell = cellScores(inWindow(clean, FROZEN_LO, FROZEN_HI), arm)
        frozenRaw.join(frozenCell, on="user", how="full", coalesce=True).write_parquet(
            armDir / "frozen_scores_relaxed.parquet")
        report["frozen"][arm] = {"rawScoreable": frozenRaw.height, "cellScoreable": frozenCell.height}

        # Figure 1 data: July 1-10 vs July 11-20, raw and cell
        w1r, w2r = rawScores(inWindow(clean, W1_LO, W1_HI), arm), rawScores(inWindow(clean, W2_LO, W2_HI), arm)
        w1c, w2c = cellScores(inWindow(clean, W1_LO, W1_HI), arm), cellScores(inWindow(clean, W2_LO, W2_HI), arm)
        binsRaw, statRaw = persistenceBins(w1r, w2r, "alphaRaw")
        binsCell, statCell = persistenceBins(w1c, w2c, "alphaCell")
        pl.concat([binsRaw.with_columns(score=pl.lit("raw")),
                   binsCell.with_columns(score=pl.lit("cell"))]).write_csv(
            armDir / "fig1_persistence_bins.csv")
        report["persistence"] += [{**statRaw, "arm": arm}, {**statCell, "arm": arm}]

        # Table 1 data: panel A deciles by raw, panel B deciles by cell
        pl.concat([
            panel(frozenRaw, "alphaRaw", clean, portrait, arm),
            panel(frozenCell, "alphaCell", clean, portrait, arm),
        ]).write_csv(armDir / "table1_panels.csv")

    (OUTPUT / "s2_exhibits.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
