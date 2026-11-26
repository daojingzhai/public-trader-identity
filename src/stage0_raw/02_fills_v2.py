"""Extract BTC/ETH/SOL fill records (both sides) for July 1-20 into per-day parquet.

One row per fill record; maker and taker rows pair on tid. Correctness guards:
- hourly files OVERLAP at boundaries: duplicated blocks are skipped via the same monotone
  block-number guard as 01_bbo.py (within a day) -- cross-day duplicates are removed at load
  time in 03_markouts.py by unique(tid, user);
- extends the hlio flattener with the fields it drops: per-fill millisecond event time
  (timeMs), the liquidation object flag, deployerFee, builderFee.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
import hlio

FILLS_ROOT = Path('/path/to/scratch/hyperliquid_July2026/node_fills_streaming/hourly')
OUT_DIR = Path('/path/to/toxicity/part1/out/fills_v2')
COINS = ('BTC', 'ETH', 'HYPE', 'SOL', 'ZEC', 'LIT', 'XRP', 'PUMP', 'NEAR', 'WLD')
DAYS = [f'202607{d:02d}' for d in range(1, 31)]
NODE2_FILLS = Path('/path/to/scratch/hyperliquid_July2026_node2/'
                   'node_fills_streaming/hourly')


def fillPath(day: str, h: int) -> Path:
    if day == '20260730' and h >= 20:
        return NODE2_FILLS / day / f'{h}.zst'
    return FILLS_ROOT / day / f'{h}.zst'

SCHEMA = {'day': pl.Utf8, 'blockNumber': pl.Int64, 'blockTime': pl.Utf8, 'timeMs': pl.Int64,
          'user': pl.Utf8, 'coin': pl.Utf8, 'side': pl.Utf8, 'px': pl.Float64,
          'sz': pl.Float64, 'startPosition': pl.Float64, 'closedPnl': pl.Float64,
          'crossed': pl.Boolean, 'fee': pl.Float64, 'deployerFee': pl.Float64,
          'builderFee': pl.Float64, 'oid': pl.Int64, 'tid': pl.Int64, 'twapId': pl.Int64,
          'isLiquidation': pl.Boolean}


def runDay(day: str) -> str:
    if (OUT_DIR / f'{day}.parquet').exists():                  # resume-safe
        return f'{day}: exists, skipped'
    rows = []
    maxBlock = -1                                              # monotone dedup guard
    curBlock, skipBlock = None, False
    for h in range(24):
        path = fillPath(day, h)
        if not path.exists():
            continue
        for meta, ev in hlio.iterEvents(path):
            bn = meta['block_number']
            if bn != curBlock:
                curBlock = bn
                skipBlock = bn < maxBlock  # equal = fragment continuation, keep
                if not skipBlock:
                    maxBlock = bn
            if skipBlock:
                continue
            user, f = ev[0], ev[1]
            if f.get('coin') not in COINS:
                continue
            rows.append((day, bn, meta['block_time'], f.get('time'), user, f['coin'],
                         f['side'], float(f['px']), float(f['sz']),
                         float(f.get('startPosition') or 0), float(f.get('closedPnl') or 0),
                         bool(f.get('crossed')), float(f.get('fee') or 0),
                         float(f.get('deployerFee') or 0), float(f.get('builderFee') or 0),
                         f.get('oid'), f.get('tid'), f.get('twapId'),
                         f.get('liquidation') is not None))
    df = pl.DataFrame(rows, schema=SCHEMA, orient='row')
    df = df.with_columns(pl.col('blockTime').str.to_datetime(time_unit='ns'),
                         pl.from_epoch('timeMs', time_unit='ms').alias('eventTime'))
    df.write_parquet(OUT_DIR / f'{day}.parquet')
    return f'{day}: {len(df):,} fill rows'


if __name__ == '__main__':
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        print(runDay(DAYS[int(sys.argv[1])]), flush=True)
    else:
        with Pool(2) as pool:
            for msg in pool.imap_unordered(runDay, DAYS):
                print(msg, flush=True)