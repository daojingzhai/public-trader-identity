"""Replay wallet-owned quotes and emit toxic-wallet depth states."""

import argparse
import bisect
import datetime
import glob
import json
import os
from pathlib import Path

import polars as pl
import zstandard

import hlio


DIFFS_ROOT = Path(
    "/path/to/scratch/hyperliquid_July2026/"
    "node_raw_book_diffs_streaming/hourly"
)
BBO_ROOT = Path("/path/to/toxicity/part1/out/bbo_depth")
IDENTITY10_ROOT = Path(os.environ.get(
    "IDENTITY10_ROOT", "/path/to/scratch/r729_identity"
))
IDENTITY5_ROOT = Path(os.environ.get(
    "IDENTITY5_ROOT", "/path/to/scratch/r729_identity5"
))
OUTPUT = Path(os.environ.get(
    "QUOTE_DEPTH_OUTPUT", "/path/to/scratch/r729_big_quote_depth"
))
COINS = ["BTC", "ETH", "HYPE", "SOL", "ZEC"]
SCHEMES = ["frozen", "rolling10", "rolling5"]
CUTOFFS = ["w05", "w10", "w20"]
DEFINITIONS = [f"{scheme}_{cutoff}" for scheme in SCHEMES for cutoff in CUTOFFS]
NEAR_BPS = 5.0
BATCH_ROWS = 100_000
UTC = datetime.timezone.utc

# July 10 is a full warm-up day for the first estimation observation on July 11.
SEGMENTS = [
    ("S4", ("20260710", 0), ("20260715", 8), "2026-07-10T00", "2026-07-15T08:52:50"),
    ("S5", ("20260715", 9), ("20260716", 13), "2026-07-15T09", "2026-07-16T13:58:52"),
    ("S6", ("20260716", 14), ("20260716", 18), "2026-07-16T14", "2026-07-16T18:06:14"),
    ("S7a", ("20260716", 19), ("20260720", 17), "2026-07-16T19", "2026-07-20T17:57:25"),
    ("S7b", ("20260720", 18), ("20260720", 20), "2026-07-20T18", "2026-07-20T20:57:56"),
    ("S7c", ("20260720", 21), ("20260720", 22), "2026-07-20T21", "2026-07-20T22:08:04"),
    ("S8", ("20260720", 23), ("20260724", 23), "2026-07-20T23", "2026-07-25T00"),
]
WHITELIST = {
    ("20260715", 8), ("20260716", 13), ("20260716", 18),
    ("20260720", 17), ("20260720", 20), ("20260720", 22),
}


class PriceNode:
    """One node in a price-indexed treap with subtree notional sums."""

    __slots__ = ("key", "value", "priority", "left", "right", "total")

    def __init__(self, key: float, value: float):
        self.key = key
        self.value = value
        self.priority = (hash(key) * 11_400_714_819_323_198_485) & ((1 << 64) - 1)
        self.left = None
        self.right = None
        self.total = value


def nodeTotal(node: PriceNode | None) -> float:
    """Return a treap subtree sum."""
    return 0.0 if node is None else node.total


def refresh(node: PriceNode) -> None:
    """Refresh one treap subtree sum."""
    node.total = node.value + nodeTotal(node.left) + nodeTotal(node.right)


def rotateRight(node: PriceNode) -> PriceNode:
    """Rotate a treap node right."""
    child = node.left
    node.left = child.right
    child.right = node
    refresh(node)
    refresh(child)
    return child


def rotateLeft(node: PriceNode) -> PriceNode:
    """Rotate a treap node left."""
    child = node.right
    node.right = child.left
    child.left = node
    refresh(node)
    refresh(child)
    return child


def addNode(node: PriceNode | None, key: float, change: float) -> PriceNode:
    """Add notional at one price and return the treap root."""
    if node is None:
        return PriceNode(key, change)
    if key == node.key:
        node.value += change
    elif key < node.key:
        node.left = addNode(node.left, key, change)
        if node.left.priority < node.priority:
            node = rotateRight(node)
    else:
        node.right = addNode(node.right, key, change)
        if node.right.priority < node.priority:
            node = rotateLeft(node)
    refresh(node)
    return node


def prefixSum(node: PriceNode | None, key: float) -> float:
    """Return notional at prices no greater than key."""
    if node is None:
        return 0.0
    if key < node.key:
        return prefixSum(node.left, key)
    return nodeTotal(node.left) + node.value + prefixSum(node.right, key)


class PriceTree:
    """Maintain notional by price with logarithmic range sums."""

    def __init__(self):
        self.root = None
        self.values: dict[float, float] = {}

    def add(self, price: float, notionalChange: float) -> None:
        """Add one price-level notional change."""
        if abs(notionalChange) < 1e-12:
            return
        self.values[price] = self.values.get(price, 0.0) + notionalChange
        if abs(self.values[price]) < 1e-8:
            self.values[price] = 0.0
        self.root = addNode(self.root, price, notionalChange)

    def at(self, price: float) -> float:
        """Return notional at one exact price."""
        return max(0.0, self.values.get(price, 0.0))

    def between(self, lower: float, upper: float) -> float:
        """Return notional in one inclusive price interval."""
        return max(0.0, prefixSum(self.root, upper) - prefixSum(self.root, lower - 1e-12))


def emptyTrees() -> dict:
    """Return empty price trees for every identity scheme and cutoff."""
    return {
        definition: {coin: {side: PriceTree() for side in ["B", "A"]} for coin in COINS}
        for definition in DEFINITIONS
    }


def epoch(blockTime: str) -> float:
    """Convert the node's naive-UTC timestamp to Unix seconds."""
    return datetime.datetime.fromisoformat(blockTime[:26]).replace(tzinfo=UTC).timestamp()


def segmentFiles(firstFile: tuple, lastFile: tuple) -> list[tuple[Path, bool]]:
    """Return the existing hourly raw-book files in one segment."""
    date = datetime.datetime.strptime(firstFile[0], "%Y%m%d")
    lastDate = datetime.datetime.strptime(lastFile[0], "%Y%m%d")
    files = []
    while date <= lastDate:
        day = date.strftime("%Y%m%d")
        firstHour = firstFile[1] if day == firstFile[0] else 0
        lastHour = lastFile[1] if day == lastFile[0] else 23
        for hour in range(firstHour, lastHour + 1):
            path = DIFFS_ROOT / day / f"{hour}.zst"
            if path.exists():
                files.append((path, (day, hour) in WHITELIST))
        date += datetime.timedelta(days=1)
    return files


def membershipsFromScores(scores: pl.DataFrame) -> dict[str, dict[int, set[str]]]:
    """Return cutoff-specific daily memberships from one score panel."""
    dayGroups = scores.partition_by("scoreDay", as_dict=True)
    return {
        cutoff: {
            int(day): set(group.filter(pl.col(cutoff))["user"].to_list())
            for (day,), group in dayGroups.items()
        }
        for cutoff in CUTOFFS
    }


def loadMemberships() -> tuple[dict[str, dict[int, set[str]]], set[str]]:
    """Return all frozen/rolling memberships and their union cohort."""
    scores10 = pl.read_parquet(IDENTITY10_ROOT / "rolling_wallet_scores.parquet")
    scores5 = pl.read_parquet(IDENTITY5_ROOT / "rolling_wallet_scores.parquet")
    rolling10 = membershipsFromScores(scores10)
    rolling5 = membershipsFromScores(scores5)
    frozenDay = scores10.filter(pl.col("scoreDay") == 11)
    frozen = {
        cutoff: {-1: set(frozenDay.filter(pl.col(cutoff))["user"].to_list())}
        for cutoff in CUTOFFS
    }
    memberships = {"frozen": frozen, "rolling10": rolling10, "rolling5": rolling5}
    union = set().union(*[
        members
        for scheme in memberships.values()
        for cutoff in scheme.values()
        for members in cutoff.values()
    ])
    return memberships, union


def loadBbo(tag: str) -> dict[str, dict[str, list]]:
    """Load validated aggregate BBO changes for one reconstruction segment."""
    paths = sorted(glob.glob(str(BBO_ROOT / f"202607*_seg{tag}.parquet")))
    frame = (
        pl.concat([
            pl.read_parquet(
                path,
                columns=[
                    "coin", "blockNumber", "blockTime", "bidPx", "askPx",
                    "bidDepthUsd", "askDepthUsd",
                ],
            ).filter(pl.col("coin").is_in(COINS))
            for path in paths
        ])
        .unique(["coin", "blockNumber"], keep="last")
        .sort("coin", "blockNumber")
    )
    output = {}
    for coin in COINS:
        coinFrame = frame.filter(pl.col("coin") == coin)
        output[coin] = {column: coinFrame[column].to_list() for column in coinFrame.columns}
    return output


def loadGates(tag: str) -> dict[str, tuple[list[float], list[float]]]:
    """Load validated BBO intervals for one segment."""
    frame = pl.read_parquet(BBO_ROOT / f"gates_seg{tag}.parquet")
    output = {}
    for coin in COINS:
        rows = frame.filter(pl.col("coin") == coin).sort("validFrom")
        output[coin] = (
            rows["validFrom"].cast(pl.Datetime("ns")).cast(pl.Int64).to_numpy().tolist(),
            rows["validTo"].cast(pl.Datetime("ns")).cast(pl.Int64).to_numpy().tolist(),
        )
        output[coin] = (
            [value / 1e9 for value in output[coin][0]],
            [value / 1e9 for value in output[coin][1]],
        )
    return output


def validAt(gates: dict, coin: str, time: float) -> bool:
    """Return whether one coin-time lies in a validated BBO interval."""
    starts, ends = gates[coin]
    index = bisect.bisect_right(starts, time) - 1
    return index >= 0 and time < ends[index]


class ToxicBook:
    """Maintain live union-wallet orders under all identity definitions."""

    def __init__(self, memberships: dict, union: set[str]):
        self.memberships = memberships
        self.union = union
        self.day = None
        self.orders: dict[tuple[str, int], tuple[str, str, float, float]] = {}
        self.trees = emptyTrees()

    def reset(self) -> None:
        """Reset state after a source-stream rewind."""
        self.day = None
        self.orders.clear()
        self.trees = emptyTrees()

    def members(self, definition: str, day: int) -> set[str]:
        """Return the wallet set applicable to one definition and day."""
        scheme, cutoff = definition.split("_")
        membershipDay = -1 if scheme == "frozen" else day
        return self.memberships[scheme][cutoff].get(membershipDay, set())

    def setDay(self, day: int) -> bool:
        """Update daily memberships and rebuild all rolling live-depth trees."""
        if day == self.day:
            return False
        self.day = day
        for definition in DEFINITIONS:
            if definition.startswith("frozen_"):
                continue
            self.trees[definition] = {
                coin: {side: PriceTree() for side in ["B", "A"]} for coin in COINS
            }
            members = self.members(definition, day)
            for (user, _), (coin, side, price, size) in self.orders.items():
                if user in members:
                    self.trees[definition][coin][side].add(price, price * size)
        return True

    def changeTrees(self, user: str, coin: str, side: str, price: float, sizeChange: float) -> bool:
        """Apply one live-order change to every applicable identity definition."""
        changed = False
        for definition in DEFINITIONS:
            if user in self.members(definition, self.day):
                self.trees[definition][coin][side].add(price, price * sizeChange)
                changed = True
        return changed

    def apply(self, event: dict) -> str | None:
        """Apply one raw book diff and return the affected toxic-depth coin, if any."""
        user = event.get("user")
        coin = event.get("coin")
        if user not in self.union or coin not in COINS:
            return None
        key = (user, int(event["oid"]))
        diff = event.get("raw_book_diff")
        if isinstance(diff, str):
            old = self.orders.pop(key, None)
            if old is None:
                return None
            oldCoin, side, price, size = old
            return oldCoin if self.changeTrees(user, oldCoin, side, price, -size) else None

        kind = next(iter(diff))
        inner = diff[kind]
        if kind == "new":
            old = self.orders.pop(key, None)
            if old is not None:
                self.changeTrees(user, old[0], old[1], old[2], -old[3])
            side = event["side"]
            price = float(event["px"])
            size = float(inner["sz"])
            self.orders[key] = (coin, side, price, size)
            return coin if self.changeTrees(user, coin, side, price, size) else None
        if kind == "update":
            old = self.orders.get(key)
            if old is None:
                return None
            oldCoin, side, price, oldSize = old
            newSize = float(inner["newSz"])
            self.orders[key] = (oldCoin, side, price, newSize)
            return oldCoin if self.changeTrees(
                user, oldCoin, side, price, newSize - oldSize
            ) else None
        return None


def runSegment(segmentIndex: int) -> dict:
    """Replay one raw-book segment and write wallet-resolved toxic depth changes."""
    tag, firstFile, lastFile, productionStartText, productionEndText = SEGMENTS[segmentIndex]
    productionStart = datetime.datetime.fromisoformat(productionStartText).replace(tzinfo=UTC).timestamp()
    productionEnd = datetime.datetime.fromisoformat(productionEndText).replace(tzinfo=UTC).timestamp()
    memberships, union = loadMemberships()
    book = ToxicBook(memberships, union)
    bbo = loadBbo(tag)
    gates = loadGates(tag)
    bboPointers = {coin: -1 for coin in COINS}
    publicState = {coin: None for coin in COINS}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tagPaths = list(OUTPUT.glob(f"quote_depth_seg{tag}_part*.parquet"))
    for path in tagPaths:
        path.unlink()
    rows = []
    partIndex = 0
    lastEmittedBlock = {coin: -1 for coin in COINS}
    counts = {
        "rawEvents": 0,
        "unionEvents": 0,
        "rows": 0,
        "rewinds": 0,
    }

    def writeRows() -> None:
        """Flush one bounded batch while preserving the live replay state."""
        nonlocal rows, partIndex
        if not rows:
            return
        frame = (
            pl.DataFrame(rows)
            .with_columns(pl.col("blockTime").str.to_datetime(time_unit="ns"))
            .sort("blockNumber", "coin")
        )
        assert frame.select(pl.struct("coin", "blockNumber").n_unique()).item() == frame.height
        frame.write_parquet(
            OUTPUT / f"quote_depth_seg{tag}_part{partIndex:04d}.parquet",
            compression="zstd",
        )
        rows = []
        partIndex += 1

    def advanceBbo(block: int) -> set[str]:
        changed = set()
        for coin in COINS:
            blocks = bbo[coin]["blockNumber"]
            pointer = bboPointers[coin]
            if pointer >= 0 and block < blocks[pointer]:
                pointer = bisect.bisect_right(blocks, block) - 1
            while pointer + 1 < len(blocks) and blocks[pointer + 1] <= block:
                pointer += 1
                publicState[coin] = {name: bbo[coin][name][pointer] for name in bbo[coin]}
                if blocks[pointer] == block:
                    changed.add(coin)
            bboPointers[coin] = pointer
        return changed

    def emit(coin: str, block: int, blockTime: str) -> None:
        state = publicState[coin]
        time = epoch(blockTime)
        if (
            replayUntil is not None
            or state is None
            or not productionStart <= time < productionEnd
            or not validAt(gates, coin, time)
        ):
            return
        assert block > lastEmittedBlock[coin], (coin, block, lastEmittedBlock[coin])
        lastEmittedBlock[coin] = block
        bid, ask = float(state["bidPx"]), float(state["askPx"])
        mid = (bid + ask) / 2
        row = {
            "coin": coin,
            "blockNumber": block,
            "blockTime": blockTime,
            "bidDepthUsd": float(state["bidDepthUsd"]),
            "askDepthUsd": float(state["askDepthUsd"]),
        }
        for definition in DEFINITIONS:
            bidTree = book.trees[definition][coin]["B"]
            askTree = book.trees[definition][coin]["A"]
            row[f"{definition}TopBidUsd"] = bidTree.at(bid)
            row[f"{definition}TopAskUsd"] = askTree.at(ask)
            row[f"{definition}NearBidUsd"] = bidTree.between(
                mid * (1 - NEAR_BPS / 1e4), mid
            )
            row[f"{definition}NearAskUsd"] = askTree.between(
                mid, mid * (1 + NEAR_BPS / 1e4)
            )
        rows.append(row)
        counts["rows"] += 1
        if len(rows) >= BATCH_ROWS:
            writeRows()

    buffer = []
    metadata = None
    currentBlock = None
    maximumBlock = -1
    replayUntil = None

    def flush() -> None:
        nonlocal buffer, metadata
        if metadata is None:
            return
        block = int(metadata["block_number"])
        blockTime = metadata["block_time"]
        day = datetime.datetime.fromtimestamp(epoch(blockTime), tz=UTC).day
        dayChanged = book.setDay(day)
        changedCoins = advanceBbo(block)
        for event in buffer:
            counts["rawEvents"] += 1
            changedCoin = book.apply(event)
            if changedCoin is not None:
                counts["unionEvents"] += 1
                changedCoins.add(changedCoin)
        if dayChanged:
            changedCoins.update(COINS)
        for coin in changedCoins:
            emit(coin, block, blockTime)
        buffer, metadata = [], None

    for path, corruptAllowed in segmentFiles(firstFile, lastFile):
        try:
            for meta, event in hlio.iterEvents(path):
                block = int(meta["block_number"])
                if block != currentBlock:
                    flush()
                    previousBlock = currentBlock
                    currentBlock = block
                    if replayUntil is None and block < maximumBlock:
                        counts["rewinds"] += 1
                        replayUntil = maximumBlock
                        book.reset()
                        bboPointers = {coin: -1 for coin in COINS}
                        publicState = {coin: None for coin in COINS}
                    elif replayUntil is not None and previousBlock is not None and block < previousBlock:
                        counts["rewinds"] += 1
                        book.reset()
                        bboPointers = {coin: -1 for coin in COINS}
                        publicState = {coin: None for coin in COINS}
                    elif replayUntil is not None and block > replayUntil:
                        replayUntil = None
                        maximumBlock = block
                    else:
                        maximumBlock = max(maximumBlock, block)
                if event.get("coin") in COINS:
                    buffer.append(event)
                    metadata = meta
        except zstandard.ZstdError:
            if not corruptAllowed:
                raise
            buffer, metadata = [], None
            continue

    flush()
    writeRows()
    counts.update({
        "segment": tag,
        "walletUnion": len(union),
        "outputRows": counts["rows"],
        "parts": partIndex,
        "batchRows": BATCH_ROWS,
    })
    (OUTPUT / f"quote_depth_seg{tag}.json").write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=2))
    return counts


def main() -> None:
    """Run one segment selected by a stable integer index."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--segment", type=int, required=True)
    arguments = parser.parse_args()
    runSegment(arguments.segment)


if __name__ == "__main__":
    main()
