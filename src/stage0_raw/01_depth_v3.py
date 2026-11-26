"""Build a validated BBO + top-of-book DEPTH series from raw book diffs (exp20260726, P1.1).

Outputs per day: bbo_depth/{day}.parquet -- (coin, blockNumber, blockTime, bidPx, askPx,
bidSz, askSz, mid, spread, imbalance), one row per block in which the best price OR the
best-level size changed; and a single gates.parquet -- (coin, validFrom, validTo) intervals
during which the reconstruction is validated. Downstream joins must treat times outside these
intervals as INVALID, not as unchanged quotes. Depth = aggregate size resting at the best
level (already maintained by CoinBook for the price replay; we now emit it). imbalance is the
USD depth imbalance (bidUsd-askUsd)/(bidUsd+askUsd); windowed OFI is derived downstream where
the decision-block frame is known. Depth validity across restarts is checked by depth_validate.py
(the mid-agreement gate governs price validity; depth at the best converges under the same warmup,
verified <1% deviation across warmup start-hours in probe_book_depth.py).

Correctness design (review round 3):
- ALL epoch conversions are explicit UTC (node timestamps are naive-UTC strings; naive
  .timestamp() would shift by the machine's timezone).
- SEQUENTIALLY CARRIED STATE: four 5-day segments, each seeded by the previous day as
  warm-up (June 30 provides only hours 22-23, so segment 1's warm-up is ~2 hours; the
  validation gate, not the warm-up length, is what admits emissions); state carries across
  days within a segment.
- VALIDATION GATING: a coin emits only while its reconstructed mid agrees with the
  independent asset-context mid (10 s API poll of the real book) within TOL_BPS for
  GATE_STREAK consecutive ticks. Open intervals are written to gates.parquet with the
  conservative end = last agreeing tick. Per-day median/p99 agreement (bps) is printed.
- Hourly files FRAGMENT boundary blocks: the same block number ends one file with part of
  its events and starts the next with the remainder (verified: all 19 overlaps in the
  Jul 1-4 range are complementary fragments, none are duplicates). Every envelope is
  therefore applied exactly once IN STREAM ORDER -- no block-number skipping; output rows
  are deduplicated per (coin, blockNumber) keeping the final state. Rare out-of-order
  envelopes (1 observed) are applied as seen and counted.
- ZERO-CORRUPTION POLICY: any zstandard.ZstdError aborts the segment. Incremental book
  state after a corrupt file is not reliably recoverable without a snapshot; if the input
  integrity scan finds corrupt files, segments must be restructured around them.
"""
import datetime
import heapq
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import polars as pl
import zstandard

sys.path.insert(0, str(Path(__file__).parent))
import hlio

DIFFS_ROOT = Path('/path/to/scratch/hyperliquid_July2026/node_raw_book_diffs_streaming/hourly')
CTX_ROOT = Path('/path/to/scratch/hyperliquid_July2026/asset_ctxs')
OUT_DIR = Path('/path/to/toxicity/part1/out/bbo_depth_v3')   # fresh tree (run first-to-last, do not clobber prior bbo/)
COINS = ('BTC', 'ETH', 'HYPE', 'SOL', 'ZEC', 'LIT', 'XRP', 'PUMP', 'NEAR', 'WLD')
# Segments seamed at the SIX corrupt (verified: deterministic dual-decoder failure)
# book-diff files. Each corrupt file is consumed up to its probed last good block
# (WHITELIST below); its remainder is the only lost data. Every segment rebuilds from an
# empty book with a 3-hour warm-up before production; the ctx gate governs admission.
# Production windows (prodEnd = probed last good block time at seams):
# Gate-revalidated BBO reconstruction (NOT exact full-book recovery): each verified
# prefix is kept through its last complete block; the unreadable suffix is missing; the
# book restarts EMPTY at the first intact post-gap file; production starts immediately but
# nothing is emitted until 12 contemporaneous ctx ticks pass the gate; later gate failures
# invalidate intervals downstream. Latent resting-order errors can survive while the mid
# agrees -- disclosed in the paper; the July 12 diagnostic measures restarted-vs-continuous
# bid, ask, mid AND spread.
SEGMENTS = [
    ('S1', ('20260630', 22), ('20260704', 12), '2026-07-01T00', '2026-07-04T12:19:04'),
    ('S2', ('20260704', 13), ('20260706', 10), '2026-07-04T13', '2026-07-06T10:58:20'),
    ('S3', ('20260706', 11), ('20260709', 23), '2026-07-06T11', '2026-07-09T23:12:39'),
    ('S4', ('20260710', 0),  ('20260715', 8),  '2026-07-10T00', '2026-07-15T08:52:50'),
    ('S5', ('20260715', 9),  ('20260716', 13), '2026-07-15T09', '2026-07-16T13:58:52'),
    ('S6', ('20260716', 14), ('20260716', 18), '2026-07-16T14', '2026-07-16T18:06:14'),
    # cluster copies of 0720 h17/h20/h22 are recovery-note zero-filled: S7 re-seamed around them,
    # each consumed to its probed last good block (probes 2026-07-25 on the ddrescue copies).
    ('S7a', ('20260716', 19), ('20260720', 17), '2026-07-16T19', '2026-07-20T17:57:25'),
    ('S7b', ('20260720', 18), ('20260720', 20), '2026-07-20T18', '2026-07-20T20:57:56'),
    ('S7c', ('20260720', 21), ('20260720', 22), '2026-07-20T21', '2026-07-20T22:08:04'),
    ('S8', ('20260720', 23), ('20260724', 23), '2026-07-20T23', '2026-07-25T00'),
    ('S9',  ('20260724', 21), ('20260728', 6),  '2026-07-25T00', '2026-07-28T06:06:45'),
    ('S10', ('20260729', 4),  ('20260730', 20), '2026-07-29T04:23:20', '2026-07-30T20:00:00'),
    ('S11', ('20260730', 15), ('20260731', 0),  '2026-07-30T20:00:00', '2026-07-31T00:10:00'),
]
NODE2_ROOT = Path('/path/to/scratch/hyperliquid_July2026_node2/'
                  'node_raw_book_diffs_streaming/hourly')
ROOT_OVERRIDES = {'S11': NODE2_ROOT}

# corrupt files consumed as prefixes: ZstdError here is EXPECTED at the probed block;
# a ZstdError anywhere else remains fatal.
WHITELIST = {('20260704', 12), ('20260706', 10), ('20260709', 23),
             ('20260715', 8), ('20260716', 13), ('20260716', 18),
             ('20260720', 17), ('20260720', 20), ('20260720', 22)}
EPS = 1e-9
NEAR_BPS = 5.0                                          # near-depth half-width; swept by the band ladder
TOL_BPS = 25.0
GATE_STREAK = 12                                        # consecutive agreeing ticks (~2 min)
MAX_TICK_GAP_S = 30.0                                   # ctx outage: close gate, reset streak
UTC = datetime.timezone.utc


def utcEpoch(blockTime: str) -> float:
    """Node timestamps are naive-UTC strings with ns precision; parse EXPLICITLY as UTC."""
    return (datetime.datetime.fromisoformat(blockTime[:26])
            .replace(tzinfo=UTC).timestamp())


def naiveUtc(epoch: float) -> datetime.datetime:
    """Epoch -> naive-UTC datetime (matches how polars parses the node's time strings)."""
    return datetime.datetime.fromtimestamp(epoch, tz=UTC).replace(tzinfo=None)


class CoinBook:
    """Aggregate size per price level per side; best prices via lazy-deletion heaps."""

    def __init__(self) -> None:
        self.oidMap: dict[int, tuple[str, float, float]] = {}
        self.levels = {'A': {}, 'B': {}}
        self.heapA: list[float] = []
        self.heapB: list[float] = []
        self.sortedA: list[float] = []
        self.sortedB: list[float] = []

    def _addLevel(self, side: str, px: float) -> None:
        import bisect
        bisect.insort(self.sortedA if side == 'A' else self.sortedB, px)

    def _dropLevel(self, side: str, px: float) -> None:
        import bisect
        arr = self.sortedA if side == 'A' else self.sortedB
        i = bisect.bisect_left(arr, px)
        if i < len(arr) and arr[i] == px:
            arr.pop(i)

    def nearUsd(self, mid: float) -> tuple[float, float]:
        """All-wallet resting USD within [mid*(1-w), mid] bids and [mid, mid*(1+w)] asks.

        The half-width is the module constant NEAR_BPS (5 bp in the paper). It is read at call
        time so a driver can sweep it for the band-robustness ladder without editing this file.
        """
        import bisect
        NEAR = NEAR_BPS / 1e4
        lvB, lvA = self.levels['B'], self.levels['A']
        b0 = bisect.bisect_left(self.sortedB, mid * (1 - NEAR))
        b1 = bisect.bisect_right(self.sortedB, mid)
        a0 = bisect.bisect_left(self.sortedA, mid)
        a1 = bisect.bisect_right(self.sortedA, mid * (1 + NEAR))
        nb = sum(px * lvB[px] for px in self.sortedB[b0:b1])
        na = sum(px * lvA[px] for px in self.sortedA[a0:a1])
        return nb, na

    def apply(self, ev: dict) -> None:
        diff = ev.get('raw_book_diff')
        oid, side = ev.get('oid'), ev.get('side')
        px = float(ev.get('px'))
        lv = self.levels[side]
        if isinstance(diff, str):                       # "remove"
            entry = self.oidMap.pop(oid, None)
            if entry is None:
                return
            lv[px] = lv.get(px, 0.0) - entry[2]
            if lv.get(px, 0.0) <= EPS:
                lv.pop(px, None)
                self._dropLevel(side, px)
            return
        kind = next(iter(diff))
        inner = diff[kind]
        if kind == 'new':
            sz = float(inner['sz'])
            self.oidMap[oid] = (side, px, sz)
            wasEmpty = px not in lv
            lv[px] = lv.get(px, 0.0) + sz
            if wasEmpty:
                heapq.heappush(self.heapA if side == 'A' else self.heapB,
                               px if side == 'A' else -px)
                self._addLevel(side, px)
        elif kind == 'update':
            newSz = float(inner['newSz'])
            entry = self.oidMap.get(oid)
            if entry is None:
                return
            lv[px] = lv.get(px, 0.0) + (newSz - entry[2])
            self.oidMap[oid] = (side, px, newSz)
            if lv.get(px, 0.0) <= EPS:
                lv.pop(px, None)
                self._dropLevel(side, px)

    def best(self) -> tuple[float | None, float | None]:
        lvA, lvB = self.levels['A'], self.levels['B']
        while self.heapA and self.heapA[0] not in lvA:
            heapq.heappop(self.heapA)
        while self.heapB and -self.heapB[0] not in lvB:
            heapq.heappop(self.heapB)
        return (-self.heapB[0] if self.heapB else None,
                self.heapA[0] if self.heapA else None)

    def bestWithSize(self) -> tuple[float | None, float | None, float | None, float | None]:
        """Best (bid, ask) prices AND the aggregate size resting at each best level."""
        bid, ask = self.best()
        bidSz = self.levels['B'][bid] if bid is not None else None
        askSz = self.levels['A'][ask] if ask is not None else None
        return bid, ask, bidSz, askSz


def loadCtxMids(days: list[str]) -> dict[str, tuple[list[float], list[float]]]:
    """Independent mid per coin from the asset-context poller: (utcEpoch[], midPx[]).

    Append-style ndjson can end mid-line inside a valid zstd file; unparseable lines are
    skipped and counted (they are a validation-aid gap of one 10 s tick, not data loss)."""
    series: dict[str, tuple[list[float], list[float]]] = {c: ([], []) for c in COINS}
    dctx = zstandard.ZstdDecompressor()
    badLines = 0
    for day in days:
        for path in sorted(p for p in (CTX_ROOT / day).glob('*.ndjson.zst')
                           if not p.name.startswith('._')):
            with open(path, 'rb') as fh, dctx.stream_reader(fh) as reader:
                text = reader.read().decode(errors='replace')
            for line in text.splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    badLines += 1
                    continue
                t = datetime.datetime.fromisoformat(
                    row['t'].replace('Z', '+00:00')).timestamp()   # tz-aware: exact
                names = [u['name'] for u in row['d'][0]['universe']]
                for c in COINS:
                    ctx = row['d'][1][names.index(c)]
                    if ctx.get('midPx') is not None:
                        series[c][0].append(t)
                        series[c][1].append(float(ctx['midPx']))
    if badLines:
        print(f'ctx loader: skipped {badLines} unparseable lines over {days[0]}-{days[-1]}',
              flush=True)
    return series


def segmentFiles(tag: str, firstFile: tuple, lastFile: tuple) -> tuple[list, list]:
    """Hourly files from firstFile to lastFile inclusive, excluding corrupt ones."""
    d = datetime.datetime.strptime(firstFile[0], '%Y%m%d')
    endD = datetime.datetime.strptime(lastFile[0], '%Y%m%d')
    files, days = [], []
    while d <= endD:
        day = d.strftime('%Y%m%d')
        days.append(day)
        h0 = firstFile[1] if day == firstFile[0] else 0
        h1 = lastFile[1] if day == lastFile[0] else 23
        for h in range(h0, h1 + 1):
            p = ROOT_OVERRIDES.get(tag, DIFFS_ROOT) / day / f'{h}.zst'
            if p.exists():
                files.append((p, (day, h) in WHITELIST))
        d += datetime.timedelta(days=1)
    return files, days


def runSegment(seg: tuple) -> str:
    tag, firstFile, lastFile, prodStartS, prodEndS = seg
    prodStart = datetime.datetime.fromisoformat(prodStartS).replace(tzinfo=UTC).timestamp()
    prodEnd = datetime.datetime.fromisoformat(prodEndS).replace(tzinfo=UTC).timestamp()
    files, allDays = segmentFiles(tag, firstFile, lastFile)
    d0 = naiveUtc(prodStart).date()
    segDays = []
    while datetime.datetime(d0.year, d0.month, d0.day,
                            tzinfo=UTC).timestamp() < prodEnd:
        segDays.append(d0.strftime('%Y%m%d'))
        d0 += datetime.timedelta(days=1)
    outPrefix = 'diag_' if tag == 'DIAG' else ''
    if all((OUT_DIR / f'{outPrefix}{d}_seg{tag}.parquet').exists() for d in segDays):   # resume-safe
        return f'seg {tag}: exists, skipped'
    firstEpoch = (datetime.datetime.strptime(allDays[0], '%Y%m%d')
                  .replace(hour=firstFile[1], tzinfo=UTC).timestamp())
    ctx = loadCtxMids(allDays)
    for c in COINS:                                     # clip ctx to the segment's inputs:
        times, mids = ctx[c]                            # earlier same-day ticks must never
        k = 0                                           # validate a fresh book
        while k < len(times) and times[k] < firstEpoch:
            k += 1
        ctx[c] = (times[k:], mids[k:])
    ctxPtr = {c: 0 for c in COINS}
    streak = {c: 0 for c in COINS}
    lastTick = {c: 0.0 for c in COINS}
    gateOpen = {c: False for c in COINS}
    openedAt = {c: 0.0 for c in COINS}
    lastGood = {c: 0.0 for c in COINS}
    intervals: dict[str, list[tuple[float, float]]] = {c: [] for c in COINS}
    agreeLog: dict[tuple[str, str], list[float]] = {}

    books = {c: CoinBook() for c in COINS}
    last: dict[str, tuple] = {}
    rows = []
    maxBlock = -1
    rewinds = [0]
    crossResets = [0]

    def closeGate(c: str) -> None:
        if gateOpen[c] and lastGood[c] > openedAt[c]:
            intervals[c].append((openedAt[c], lastGood[c]))
        gateOpen[c] = False

    def gateUpdate(tEpoch: float, blockMeta: dict) -> None:
        """Consume ctx ticks up to tEpoch; maintain streaks, gates and open intervals."""
        for c in COINS:
            times, mids = ctx[c]
            p = ctxPtr[c]
            while p < len(times) and times[p] <= tEpoch:
                if lastTick[c] and times[p] - lastTick[c] > MAX_TICK_GAP_S:
                    closeGate(c)                        # ctx outage: interval cannot span it
                    streak[c] = 0
                lastTick[c] = times[p]
                bid, ask = books[c].best()
                agree = False
                if bid and ask and bid < ask:
                    diffBps = abs((bid + ask) / 2 - mids[p]) / mids[p] * 1e4
                    day = naiveUtc(times[p]).strftime('%Y%m%d')
                    agreeLog.setdefault((day, c), []).append(diffBps)
                    agree = diffBps <= TOL_BPS
                if agree:
                    lastGood[c] = times[p]
                    streak[c] += 1
                else:
                    if gateOpen[c]:                     # gate closes at last good tick
                        closeGate(c)
                    streak[c] = 0
                if not gateOpen[c] and streak[c] >= GATE_STREAK:
                    gateOpen[c] = True                  # gate opens: emit current best
                    openedAt[c] = utcEpoch(blockMeta['block_time'])
                    bid, ask, bidSz, askSz = books[c].bestWithSize()
                    if bid and ask:
                        last[c] = (bid, ask, bidSz, askSz)
                        nb, na = books[c].nearUsd((bid + ask) / 2)
                        rows.append((c, blockMeta['block_number'],
                                     blockMeta['block_time'], bid, ask, bidSz, askSz, nb, na))
                p += 1
            ctxPtr[c] = p

    st = {'buf': [], 'meta': None}                     # block buffer: apply only complete blocks

    def flushBlock() -> None:
        if st['meta'] is None:
            return
        touched = set()
        for e in st['buf']:
            books[e['coin']].apply(e)
            touched.add(e['coin'])
        bm = st['meta']
        gateUpdate(utcEpoch(bm['block_time']), bm)
        for c in touched:
            bid, ask, bidSz, askSz = books[c].bestWithSize()
            if bid and ask and bid >= ask:
                # crossed book: hard evidence the stream silently dropped events (observed
                # around node-restart catch-up windows). Self-heal: reset THIS coin, close
                # its gate, re-admit on renewed ctx agreement; never emit the bad state.
                crossResets[0] += 1
                closeGate(c)
                streak[c] = 0
                books[c] = CoinBook()
                last.pop(c, None)
                continue
            if not gateOpen[c]:
                continue
            if bid and ask and (bid, ask, bidSz, askSz) != last.get(c):   # best price OR size changed
                last[c] = (bid, ask, bidSz, askSz)
                nb, na = books[c].nearUsd((bid + ask) / 2)
                rows.append((c, bm['block_number'], bm['block_time'], bid, ask, bidSz, askSz, nb, na))
        st['buf'], st['meta'] = [], None

    curBlock = None                                    # persists across files: a boundary
    for path, corruptOk in files:                      # fragment continues its open block
        try:
            for meta, ev in hlio.iterEvents(path):
                bn = meta['block_number']
                if bn != curBlock:
                    flushBlock()                       # envelope boundary: apply buffer
                    curBlock = bn
                    if bn < maxBlock:
                        # node-restart REWIND: the stream that follows is an authoritative
                        # re-emission of earlier blocks. Applying it onto current state
                        # would double-apply; instead reset the books and let the replay
                        # rebuild state from scratch -- the gate re-admits on agreement.
                        rewinds[0] += 1
                        for c in COINS:
                            closeGate(c)
                            streak[c] = 0
                        books.clear()
                        books.update({c: CoinBook() for c in COINS})
                        last.clear()
                        maxBlock = bn
                    else:
                        maxBlock = bn
                if ev.get('coin') not in books:
                    continue
                st['buf'].append(ev)
                st['meta'] = meta
        except zstandard.ZstdError as err:
            if not corruptOk:                          # unexpected corruption: fatal
                raise RuntimeError(f'corrupt input {path.parent.name}/{path.name}: {err}; '
                                   'not in the verified whitelist') from err
            st['buf'], st['meta'] = [], None           # drop the cut partial block entirely
            continue
        flushBlock()                                   # intact file: final block is complete

    for c in COINS:                                     # close any interval still open
        closeGate(c)

    df = pl.DataFrame(rows, schema=['coin', 'blockNumber', 'blockTime', 'bidPx', 'askPx',
                                    'bidSz', 'askSz', 'nearBidUsd', 'nearAskUsd'],
                      orient='row').unique(subset=['coin', 'blockNumber'], keep='last')
    bidUsd, askUsd = pl.col('bidPx') * pl.col('bidSz'), pl.col('askPx') * pl.col('askSz')
    df = (df.with_columns(pl.col('blockTime').str.to_datetime(time_unit='ns'))
          .with_columns(day=pl.col('blockTime').dt.strftime('%Y%m%d'),
                        mid=(pl.col('bidPx') + pl.col('askPx')) / 2,
                        spread=pl.col('askPx') - pl.col('bidPx'),
                        bidDepthUsd=bidUsd, askDepthUsd=askUsd,     # names s3c_join.attachValidatedBbo expects
                        imbalance=(bidUsd - askUsd) / (bidUsd + askUsd),
                        nearImbalance=(pl.col('nearBidUsd') - pl.col('nearAskUsd'))
                        / (pl.col('nearBidUsd') + pl.col('nearAskUsd')))
          .sort('coin', 'blockNumber'))
    clipped = [(c, max(a, prodStart), min(b, prodEnd))
               for c in COINS for a, b in intervals[c]
               if min(b, prodEnd) > max(a, prodStart)]  # clip to the production window
    gates = pl.DataFrame([(c, naiveUtc(a), naiveUtc(b)) for c, a, b in clipped],
                         schema=['coin', 'validFrom', 'validTo'], orient='row')
    gates.write_parquet(OUT_DIR / f'{outPrefix}gates_seg{tag}.parquet')
    validSecs = {c: sum(b - a for cc, a, b in clipped if cc == c) for c in COINS}
    prodSecs = prodEnd - prodStart
    df = df.filter((pl.col('blockTime') >= naiveUtc(prodStart))
                   & (pl.col('blockTime') < naiveUtc(prodEnd)))
    msgs = []
    for day in segDays:                                 # split output by CALENDAR date
        sub = df.filter(pl.col('day') == day).drop('day')
        crossed = sub.filter(pl.col('bidPx') >= pl.col('askPx')).height
        if crossed:                                     # zero tolerance: fail the stage
            raise RuntimeError(f'{day}: {crossed} crossed-book rows -- reconstruction bug')
        prefix = 'diag_' if tag == 'DIAG' else ''
        sub.write_parquet(OUT_DIR / f'{prefix}{day}_seg{tag}.parquet')
        stats = {}
        for c in COINS:
            v = sorted(agreeLog.get((day, c), []))
            stats[c] = f'med {v[len(v) // 2]:.1f} p99 {v[int(len(v) * .99)]:.1f}' if v else 'n/a'
        cov = {c: f'{validSecs[c] / prodSecs:.1%}' for c in COINS}
        msgs.append(f'{day}(seg{tag}): {len(sub):,} rows, agree(bps) {stats}, '
                    f'segValidShare {cov}')
    if rewinds[0]:
        msgs.append(f'  note: {rewinds[0]} node-restart rewinds (book reset + gate re-admission)')
    if crossResets[0]:
        msgs.append(f'  note: {crossResets[0]} crossed-book self-heals (coin reset + re-admission)')
    return '\n'.join(msgs)


def runSegmentSafe(seg: tuple) -> str:
    """One segment's failure must not kill the pool; 03's manifest check gates gaps."""
    try:
        return runSegment(seg)
    except Exception as err:
        return f'seg {seg[0]} FAILED: {err}'


if __name__ == '__main__':
    FULL_SEGMENTS = list(SEGMENTS)
    if len(sys.argv) > 1:
        SEGMENTS = [s for s in SEGMENTS if s[0] in sys.argv[1:]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for tag, ff, lf, ps, pe in FULL_SEGMENTS:
        if tag == 'DIAG':
            continue
        p0, p1 = (datetime.datetime.fromisoformat(x).replace(tzinfo=UTC) for x in (ps, pe))
        d0 = p0.date()
        while datetime.datetime(d0.year, d0.month, d0.day,
                                tzinfo=UTC) < p1:
            manifest.append({'file': f'{d0.strftime("%Y%m%d")}_seg{tag}.parquet',
                             'seg': tag, 'prodStart': ps, 'prodEnd': pe})
            d0 += datetime.timedelta(days=1)
    with open(OUT_DIR / 'manifest.json', 'w') as fh:
        json.dump(manifest, fh, indent=1)
    with Pool(4) as pool:
        for msg in pool.imap_unordered(runSegmentSafe, SEGMENTS):
            print(msg, flush=True)
