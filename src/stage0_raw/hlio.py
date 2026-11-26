"""Readers for Hyperliquid Level-4 node stream files.

Every node stream (order statuses, book diffs, fills, twap statuses, misc events)
is stored as zstd-compressed, newline-delimited JSON where each line is a *block
envelope*:

    {"local_time", "block_time", "block_number", "events": [ ...records... ]}

The actual records live in `events`, so any analysis must explode that array to
get record-level rows. These helpers stream the compressed file (never holding the
full ~20 GB/hour uncompressed in memory) and flatten each stream into a tidy
polars DataFrame.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import orjson
import polars as pl
import zstandard as zstd

# Sample data lives at <repo>/data/sample regardless of the notebook's cwd.
SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"

READ_CHUNK = 1 << 22  # 4 MiB decompressed-read chunk


def iterBlocks(path: str | Path) -> Iterator[dict]:
    """Yield decoded block-envelope dicts from a .zst nested-NDJSON stream, streaming."""
    dctx = zstd.ZstdDecompressor()
    with open(path, "rb") as fh, dctx.stream_reader(fh) as reader:
        buf = b""
        while True:
            chunk = reader.read(READ_CHUNK)
            if not chunk:
                break
            buf += chunk
            *lines, buf = buf.split(b"\n")  # keep trailing partial line in buf
            for line in lines:
                if line:
                    yield orjson.loads(line)
        if buf.strip():
            yield orjson.loads(buf)


def iterEvents(path: str | Path, maxEvents: int | None = None) -> Iterator[tuple[dict, object]]:
    """Yield (blockMeta, event) pairs, flattening events[]; stop after maxEvents."""
    n = 0
    for blk in iterBlocks(path):
        meta = {
            "block_number": blk["block_number"],
            "block_time": blk["block_time"],
            "local_time": blk["local_time"],
        }
        for ev in blk["events"]:
            yield meta, ev
            n += 1
            if maxEvents is not None and n >= maxEvents:
                return


# --- per-stream row flatteners ------------------------------------------------

def _osRow(meta: dict, ev: dict) -> dict:
    """Flatten one order-status event (envelope meta + status + nested order)."""
    o = ev.get("order") or {}
    return {
        **meta,
        "event_time": ev.get("time"),
        "user": ev.get("user"),
        "status": ev.get("status"),
        "builder": ev.get("builder"),
        "coin": o.get("coin"),
        "side": o.get("side"),
        "limitPx": o.get("limitPx"),
        "sz": o.get("sz"),
        "origSz": o.get("origSz"),
        "oid": o.get("oid"),
        "orderType": o.get("orderType"),
        "tif": o.get("tif"),
        "reduceOnly": o.get("reduceOnly"),
        "isTrigger": o.get("isTrigger"),
        "triggerPx": o.get("triggerPx"),
        "isPositionTpsl": o.get("isPositionTpsl"),
        "cloid": o.get("cloid"),
    }


def _bookDiffRow(meta: dict, ev: dict) -> dict:
    """Flatten one book-diff event; raw_book_diff is a union: {"new":{sz}}, {"update":{...}},
    or the bare string "remove"."""
    diff = ev.get("raw_book_diff")
    change = sz = prevSz = None
    if isinstance(diff, str):
        change = diff  # "remove" carries no size
    elif isinstance(diff, dict):
        change = next(iter(diff), None)  # "new" | "update"
        inner = diff.get(change) or {}
        if change == "new":
            sz = inner.get("sz")  # resting size added
        elif change == "update":
            sz, prevSz = inner.get("newSz"), inner.get("origSz")  # partial fill: shrank origSz->newSz
    return {
        **meta,
        "user": ev.get("user"),
        "oid": ev.get("oid"),
        "coin": ev.get("coin"),
        "side": ev.get("side"),
        "px": ev.get("px"),
        "change": change,
        "sz": sz,
        "prevSz": prevSz,
    }


def _fillRow(meta: dict, ev: list) -> dict:
    """Flatten one fill event; each event is a [user, fillObj] 2-tuple."""
    user, f = ev[0], ev[1]
    return {
        **meta,
        "user": user,
        "coin": f.get("coin"),
        "side": f.get("side"),
        "px": f.get("px"),
        "sz": f.get("sz"),
        "startPosition": f.get("startPosition"),
        "dir": f.get("dir"),
        "closedPnl": f.get("closedPnl"),
        "crossed": f.get("crossed"),
        "fee": f.get("fee"),
        "feeToken": f.get("feeToken"),
        "oid": f.get("oid"),
        "tid": f.get("tid"),
        "twapId": f.get("twapId"),
        "cloid": f.get("cloid"),
    }


def _twapRow(meta: dict, ev: dict) -> dict:
    """Flatten one twap-status event (state is nested)."""
    s = ev.get("state") or {}
    st = ev.get("status")  # union: string ("activated"/"terminated") or {"error": msg}
    status = st if isinstance(st, str) else next(iter(st), None)
    statusDetail = st if isinstance(st, str) else next(iter(st.values()), None)
    return {
        **meta,
        "event_time": ev.get("time"),
        "twap_id": ev.get("twap_id"),
        "status": status,
        "status_detail": statusDetail,
        "coin": s.get("coin"),
        "user": s.get("user"),
        "side": s.get("side"),
        "sz": s.get("sz"),
        "executedSz": s.get("executedSz"),
        "executedNtl": s.get("executedNtl"),
        "minutes": s.get("minutes"),
        "reduceOnly": s.get("reduceOnly"),
        "randomize": s.get("randomize"),
    }


# Map stream key -> (filename, flattener). fills/misc handled specially below.
_STREAMS = {
    "os": ("os_12.zst", _osRow),
    "bookdiff": ("bookdiff_12.zst", _bookDiffRow),
    "fills": ("fills_12.zst", _fillRow),
    "twap": ("twap_12.zst", _twapRow),
}


def loadStream(stream: str, maxEvents: int | None = None, path: str | Path | None = None) -> pl.DataFrame:
    """Load a node stream into a record-level polars DataFrame.

    stream: one of "os", "bookdiff", "fills", "twap". Pass maxEvents to cap memory
    (recommended for "os"/"bookdiff"); None reads the whole hour.
    """
    fname, flat = _STREAMS[stream]
    src = Path(path) if path else SAMPLE_DIR / fname
    rows = [flat(meta, ev) for meta, ev in iterEvents(src, maxEvents)]
    return pl.DataFrame(rows)


def countStream(stream: str, path: str | Path | None = None) -> dict:
    """One streaming pass over a stream: record count, distinct blocks, time span, and
    per-status/coin/side counters plus unique-user cardinality. Memory-safe for the full
    ~20 GB/hour file. (Each line holds one event, so n_records == n_lines here.)
    """
    fname, _ = _STREAMS[stream]
    src = Path(path) if path else SAMPLE_DIR / fname
    nLines = nEvents = 0
    blocks: set[int] = set()
    firstT = lastT = None
    status, coin, side = Counter(), Counter(), Counter()
    users: set[str] = set()
    for blk in iterBlocks(src):
        nLines += 1
        blocks.add(blk["block_number"])
        if firstT is None:
            firstT = blk["block_time"]
        lastT = blk["block_time"]
        for ev in blk["events"]:
            nEvents += 1
            if stream == "fills":
                u, f = ev[0], ev[1]
                users.add(u)
                coin[f.get("coin")] += 1
                side[f.get("side")] += 1
            else:
                o = ev.get("order") or {}
                users.add(ev.get("user"))
                st = ev.get("status")
                status[st if isinstance(st, str) else "(struct)"] += 1
                coin[o.get("coin") or ev.get("coin")] += 1
                side[o.get("side") or ev.get("side")] += 1
    return {
        "n_records": nEvents,
        "n_lines": nLines,
        "n_blocks": len(blocks),
        "n_users": len(users),
        "first_time": firstT,
        "last_time": lastT,
        "status": status,
        "coin": coin,
        "side": side,
    }


def osProfile(path: str | Path | None = None) -> dict:
    """Full single-pass profile of the order-status stream: record/block/user counts,
    time span, and exact full-hour counters for status, coin, side, orderType, tif,
    reduceOnly. One ~100 s streaming pass over the ~20 GB hour (memory-safe).
    """
    src = Path(path) if path else SAMPLE_DIR / "os_12.zst"
    n = 0
    blocks: set[int] = set()
    firstT = lastT = None
    status, coin, side = Counter(), Counter(), Counter()
    otype, tif, reduceOnly = Counter(), Counter(), Counter()
    byMinute: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])  # HH:MM -> [total, rejected, canceled, filled]
    users: Counter = Counter()
    for blk in iterBlocks(src):
        blocks.add(blk["block_number"])
        if firstT is None:
            firstT = blk["block_time"]
        lastT = blk["block_time"]
        minute = blk["block_time"][11:16]
        for ev in blk["events"]:
            n += 1
            o = ev.get("order") or {}
            users[ev.get("user")] += 1
            st = ev.get("status")
            sstr = st if isinstance(st, str) else "(struct)"
            status[sstr] += 1
            coin[o.get("coin")] += 1
            side[o.get("side")] += 1
            otype[o.get("orderType")] += 1
            tif[o.get("tif")] += 1
            reduceOnly[o.get("reduceOnly")] += 1
            rec = byMinute[minute]
            rec[0] += 1
            if "Reject" in sstr:
                rec[1] += 1
            elif "ancel" in sstr:
                rec[2] += 1
            elif sstr == "filled":
                rec[3] += 1
    return {
        "n_records": n,
        "n_blocks": len(blocks),
        "n_users": len(users),
        "user_counts": users,
        "first_time": firstT,
        "last_time": lastT,
        "status": status,
        "coin": coin,
        "side": side,
        "orderType": otype,
        "tif": tif,
        "reduceOnly": reduceOnly,
        "by_minute": dict(byMinute),
    }


def toDecimal(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """Cast string price/size columns to Float64 (node writes them as strings)."""
    return df.with_columns([pl.col(c).cast(pl.Float64, strict=False) for c in cols if c in df.columns])


# --- misc_events (heterogeneous ledger union) and asset_ctxs (API poller) -----

def miscKinds(path: str | Path | None = None) -> Counter:
    """Count misc-event kinds by the single key of each event's `inner` union."""
    src = Path(path) if path else SAMPLE_DIR / "misc_12.zst"
    c: Counter = Counter()
    for blk in iterBlocks(src):
        for ev in blk["events"]:
            inner = ev.get("inner") or {}
            c[next(iter(inner), None)] += 1
    return c


def loadFunding(path: str | Path | None = None) -> pl.DataFrame:
    """Explode all Funding events into per-(user, coin) funding-rate/amount rows."""
    src = Path(path) if path else SAMPLE_DIR / "misc_12.zst"
    rows = []
    for blk in iterBlocks(src):
        for ev in blk["events"]:
            f = (ev.get("inner") or {}).get("Funding")
            if not f:
                continue
            for d in f.get("deltas", []):
                rows.append({
                    "time": ev.get("time"),
                    "user": d.get("user"),
                    "coin": d.get("coin"),
                    "funding_rate": d.get("funding_rate"),
                    "funding_amount": d.get("funding_amount"),
                    "szi": d.get("szi"),
                })
    return pl.DataFrame(rows)


def loadCtx(path: str | Path | None = None) -> pl.DataFrame:
    """Flatten metaAndAssetCtxs snapshots into per-(snapshot, coin) market-context rows.
    Each line is {t, d:[meta, ctxs]}; ctxs[i] aligns with meta.universe[i] by index.
    """
    src = Path(path) if path else SAMPLE_DIR / "ctx_12.ndjson.zst"
    rows = []
    for blk in iterBlocks(src):
        t, d = blk["t"], blk["d"]
        names = [u["name"] for u in d[0]["universe"]]
        for name, c in zip(names, d[1]):
            rows.append({
                "t": t,
                "coin": name,
                "markPx": c.get("markPx"),
                "oraclePx": c.get("oraclePx"),
                "midPx": c.get("midPx"),
                "premium": c.get("premium"),
                "funding": c.get("funding"),
                "openInterest": c.get("openInterest"),
                "dayNtlVlm": c.get("dayNtlVlm"),
            })
    return pl.DataFrame(rows)
