"""Build taker order events with price impact and realized half-spread at the horizon grid.

Event = all fills of one aggressive order (user, oid, coin). Conventions per toxicity.tex:
- m- is the BBO mid at the end of the block BEFORE the event's block (the last state a
  reacting participant could have seen); events whose m- is staler than 60s are dropped;
- event time is the millisecond fill timestamp (earliest fill of the event); horizon mids
  staler than 120s relative to the target time are set null;
- impact and realized half-spread in basis points of m-; realized spread also reported net
  of the maker fees actually paid (srealNet);
- winsorization thresholds estimated on the SCORE WINDOW ONLY (July 1-10), applied to all;
- trailing volatility uses only completed one-minute buckets (joined on bucket-end time).
Input coverage is asserted: 20 BBO days and 20 fill days.
"""
from pathlib import Path

import polars as pl

BASE = Path(__file__).parent.parent
COINS = ('BTC', 'ETH', 'HYPE', 'SOL', 'ZEC', 'LIT', 'XRP', 'PUMP', 'NEAR', 'WLD')
HORIZONS_MS = [100, 500, 1_000, 5_000, 10_000, 30_000, 60_000, 120_000, 180_000, 300_000]
WINSOR = 0.005
PRE_STALE_S = 60                                       # max staleness of m-
MID_STALE_S = 120                                      # max staleness of horizon mids

import json
manifest = json.load(open(BASE / 'out' / 'bbo_v2' / 'manifest.json'))
expectedFiles = {m['file'] for m in manifest}
bboFiles = sorted(f for f in (BASE / 'out' / 'bbo_v2').glob('*.parquet')
                  if not f.name.startswith('gates') and not f.name.startswith('diag_'))
gateFiles = sorted((BASE / 'out' / 'bbo_v2').glob('gates_seg*.parquet'))
fillFiles = sorted((BASE / 'out' / 'fills_v2').glob('*.parquet'))
gotFiles = {f.name for f in bboFiles}
# 2026-07-25: Part-2 window re-cut extends coverage to Jul 24 on the the cluster rerun
# (24 fill days; 10 gate segs: S1-S6 + S7a/b/c re-seamed at the 0720 damaged trio + S8)
assert gotFiles == expectedFiles and len(fillFiles) == 30 and len(gateFiles) == 13, \
    (f'coverage: missing {sorted(expectedFiles - gotFiles)}, '
     f'unexpected {sorted(gotFiles - expectedFiles)}, {len(fillFiles)} fill days, '
     f'{len(gateFiles)} gate files (need 13)')
gates = (pl.concat([pl.read_parquet(f) for f in gateFiles])
         .sort('coin', 'validFrom'))
overlap = (gates.with_columns(prevTo=pl.col('validTo').shift(1).over('coin'))
           .filter(pl.col('prevTo').is_not_null() & (pl.col('validFrom') < pl.col('prevTo'))))
assert overlap.height == 0, f'{overlap.height} overlapping gate intervals'
gates = (gates.with_columns(pl.col('validFrom').cast(pl.Datetime('ns')),
                            pl.col('validTo').cast(pl.Datetime('ns')))
         .sort('validFrom'))


def validAt(df: pl.DataFrame, timeCol: str) -> pl.DataFrame:
    """Mark whether timeCol falls inside a gate-open interval (else the book is INVALID,
    not merely stale -- suppressed periods must not be bridged by as-of joins)."""
    out = (df.sort(timeCol)
           .join_asof(gates.rename({'validFrom': '_vf', 'validTo': '_vt'}),
                      left_on=timeCol, right_on='_vf', by='coin', strategy='backward')
           .with_columns((pl.col(timeCol) < pl.col('_vt')).fill_null(False)
                         .alias(f'{timeCol}Valid'))
           .drop('_vf', '_vt'))
    return out

bbo = pl.concat([pl.read_parquet(f) for f in bboFiles])
nDup = len(bbo) - bbo.unique(subset=['coin', 'blockNumber']).height
assert nDup == 0, f'{nDup} duplicated (coin, blockNumber) rows across BBO files -- overlap'
bbo = (bbo
       .with_columns(mid=(pl.col('bidPx') + pl.col('askPx')) / 2,
                     spreadBps=(pl.col('askPx') - pl.col('bidPx'))
                     / ((pl.col('askPx') + pl.col('bidPx')) / 2) * 1e4))
assert bbo.filter(pl.col('bidPx') >= pl.col('askPx')).height == 0, \
    'crossed books in BBO output -- 01 should have failed'

fills = (pl.concat([pl.read_parquet(f) for f in fillFiles])
         .with_columns(pl.col('eventTime').cast(pl.Datetime('ns')))
         .sort('blockNumber', 'tid'))                  # deterministic order for first()
before = len(fills)
fills = fills.unique(subset=['tid', 'user'], keep='first')       # cross-day boundary dups
pairing = fills.group_by('tid').agg(n=pl.len(), nTaker=pl.col('crossed').sum())
badTids = pairing.filter((pl.col('n') != 2) | (pl.col('nTaker') != 1))
if badTids.height:
    badNtl = (fills.filter(pl.col('tid').is_in(badTids['tid'].implode())
                           & pl.col('crossed'))
              .select((pl.col('px') * pl.col('sz')).sum()).item() or 0)
    print(f'dropping {badTids.height:,} mispaired tids (${badNtl / 1e6:.1f}M taker notional)')
    fills = fills.filter(~pl.col('tid').is_in(badTids['tid'].implode()))
print(f'fills: {before:,} -> {len(fills):,} after dedup + strict pairing')

# taker order events: one row per aggressive order
taker = fills.filter(pl.col('crossed'))
events = (taker.group_by('user', 'oid', 'coin', maintain_order=True)
          .agg(day=pl.col('day').sort_by('blockNumber', 'tid').first(),
               blockNumber=pl.col('blockNumber').min(),
               eventTime=pl.col('eventTime').min(),
               px=(pl.col('px') * pl.col('sz')).sum() / pl.col('sz').sum(),
               sz=pl.col('sz').sum(),
               notional=(pl.col('px') * pl.col('sz')).sum(),
               side=pl.col('side').sort_by('blockNumber', 'tid').first(),
               startPosition=pl.col('startPosition').sort_by('blockNumber', 'tid').first(),
               isTwap=pl.col('twapId').is_not_null().any(),
               isLiquidation=pl.col('isLiquidation').any(),
               takerFee=pl.col('fee').sum(),
               nFills=pl.len())
          .with_columns(q=pl.when(pl.col('side') == 'B').then(1).otherwise(-1)))

# registry of ALL taker events before any markout-validity filtering (coverage inputs)
(events.select('user', 'coin', 'eventTime', 'notional', 'isTwap', 'isLiquidation')
 .with_columns(dayNum=pl.col('eventTime').dt.day().cast(pl.Int32))
 .write_parquet(BASE / 'out' / 'eventRegistry_v2.parquet'))

# maker fees per event via tid pairing (fills deduped above, so the join is 1:1 per fill)
tidMap = taker.select('user', 'oid', 'tid').rename({'user': 'takerUser', 'oid': 'takerOid'})
makerFee = (fills.filter(~pl.col('crossed')).select('tid', 'fee')
            .join(tidMap, on='tid')
            .group_by('takerUser', 'takerOid').agg(makerFee=pl.col('fee').sum())
            .rename({'takerUser': 'user', 'takerOid': 'oid'}))
events = events.join(makerFee, on=['user', 'oid'], how='left')
assert events.filter(pl.col('makerFee').is_null()).height == 0, 'maker-fee join incomplete'
events = events.with_columns(feeBps=pl.col('makerFee') / pl.col('notional') * 1e4)

# m-: BBO mid at the end of the PREVIOUS block, with a 60s staleness cut
pre = (bbo.select('coin', 'blockNumber', 'blockTime', 'mid', 'spreadBps')
       .rename({'mid': 'midPre', 'blockTime': 'preTime'}).sort('blockNumber'))
events = (events.sort('blockNumber')
          .with_columns(joinBlock=pl.col('blockNumber') - 1)
          .join_asof(pre, left_on='joinBlock', right_on='blockNumber', by='coin',
                     strategy='backward'))
events = validAt(validAt(events, 'preTime'), 'eventTime')
nBefore = len(events)
events = events.filter(pl.col('preTimeValid') & pl.col('eventTimeValid')
                       & ((pl.col('eventTime') - pl.col('preTime'))
                          .dt.total_seconds() <= PRE_STALE_S))
print(f'dropped {nBefore - len(events):,} events (stale m- or outside gate-open intervals)')
events = events.drop('preTimeValid', 'eventTimeValid')

# m(t+delta) at each horizon: as-of on millisecond event time, staleness-guarded
midT = bbo.select('coin', 'blockTime', 'mid').sort('blockTime')
maxT = bbo.group_by('coin').agg(maxTime=pl.col('blockTime').max())
events = events.join(maxT, on='coin').sort('eventTime')
for ms in HORIZONS_MS:
    ev = (events.with_columns(tgt=(pl.col('eventTime') + pl.duration(milliseconds=ms))
                              .cast(pl.Datetime('ns')))
          .sort('tgt')
          .join_asof(midT.rename({'mid': f'mid_{ms}', 'blockTime': f'midTime_{ms}'}),
                     left_on='tgt', right_on=f'midTime_{ms}', by='coin',
                     strategy='backward'))
    ev = validAt(ev, 'tgt')
    ev = ev.with_columns(
        pl.when(((pl.col('tgt') - pl.col(f'midTime_{ms}')).dt.total_seconds() > MID_STALE_S)
                | (pl.col('tgt') > pl.col('maxTime'))     # beyond observed sample end
                | ~pl.col('tgtValid'))                    # inside a suppressed interval
        .then(None).otherwise(pl.col(f'mid_{ms}')).alias(f'mid_{ms}')).drop('tgtValid')
    events = (ev.with_columns(
        (pl.col('q') * (pl.col(f'mid_{ms}') - pl.col('midPre')) / pl.col('midPre') * 1e4)
        .alias(f'impact_{ms}'),
        (pl.col('q') * (pl.col('px') - pl.col(f'mid_{ms}')) / pl.col('midPre') * 1e4)
        .alias(f'sreal_{ms}'))
        .drop('tgt', f'midTime_{ms}').sort('eventTime'))

# winsorize using SCORE-WINDOW (July 1-10) thresholds only, applied everywhere
events = events.with_columns(dayNum=pl.col('eventTime').dt.day().cast(pl.Int32))
scoreMask = pl.col('dayNum') <= 10
for ms in HORIZONS_MS:
    for col in (f'impact_{ms}', f'sreal_{ms}'):
        lo = pl.col(col).filter(scoreMask).quantile(WINSOR).over('coin')
        hi = pl.col(col).filter(scoreMask).quantile(1 - WINSOR).over('coin')
        events = events.with_columns(pl.col(col).clip(lo, hi))
    events = events.with_columns(
        (pl.col(f'sreal_{ms}') - pl.col('feeBps')).alias(f'srealNet_{ms}'))

# trailing 60-min volatility, joined on bucket-END time so only completed buckets enter
# volatility is computed SEPARATELY within each gate-open interval: the minute grid,
# forward-fill, returns and the rolling window never bridge a closed gate
bboIv = (bbo.sort('blockTime')
         .join_asof(gates.rename({'validFrom': 'ivStart', 'validTo': 'ivEnd'}),
                    left_on='blockTime', right_on='ivStart', by='coin', strategy='backward')
         .filter(pl.col('ivStart').is_not_null() & (pl.col('blockTime') < pl.col('ivEnd'))))
volParts = []
for part in bboIv.partition_by('coin', 'ivStart'):
    coin = part['coin'][0]
    g = (part.sort('blockTime')
         .group_by_dynamic('blockTime', every='1m').agg(midClose=pl.col('mid').last())
         .upsample('blockTime', every='1m')
         .with_columns(pl.col('midClose').forward_fill(limit=10))   # cap ffill at 10 min
         .with_columns(ret=pl.col('midClose').log().diff())
         .with_columns(vol60=pl.col('ret').rolling_std(60) * 1e4,
                       nOk=pl.col('ret').is_not_null().cast(pl.Int32).rolling_min(60)))
    volParts.append(g.with_columns(vol60=pl.when(pl.col('nOk') == 1).then(pl.col('vol60')),
                                   coin=pl.lit(coin))
                    .select('coin', 'blockTime', 'vol60'))
vol = (pl.concat(volParts)
       .with_columns(availAt=(pl.col('blockTime') + pl.duration(minutes=1))
                     .cast(pl.Datetime('ns')))  # bucket end
       .select('coin', 'availAt', 'vol60').sort('availAt'))
events = events.join_asof(vol, left_on='eventTime', right_on='availAt', by='coin',
                          strategy='backward')

events.write_parquet(BASE / 'out' / 'events_v2.parquet')
print(f"{len(events):,} taker order events "
      f"({events.filter(~pl.col('isTwap') & ~pl.col('isLiquidation')).height:,} clean), "
      f"{events['user'].n_unique():,} wallets, "
      f"${events['notional'].sum() / 1e9:.1f}B notional")