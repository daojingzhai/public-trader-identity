"""Holdout replay for July 25-30: day-parallel wrapper around quote_depth_multi.

Usage: s19h_replay.py <TASK_INDEX>
Four raw definitions (frozen, ebraw static; rolling10, contraw daily from the _ext sets).
Segments S9-S11 with probed production boundaries; S11 reads the node2 tree.
Output: r731_qd_ext/task_NN_D{day}_{seg}/.
"""
import datetime
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, "/path/to/toxicity/r729_big/code")
sys.path.insert(0, "/path/to/toxicity/code")
import quote_depth_multi as qdm

import os
SETS = Path(os.environ.get("R731_P2", "/path/to/scratch/r732_part2")) / "sets_3c"
OUTROOT = Path(os.environ.get("R731_P2", "/path/to/scratch/r732_part2")).parent / "r733_qd"
NODE2_DIFFS = Path("/path/to/scratch/hyperliquid_July2026_node2/"
                   "node_raw_book_diffs_streaming/hourly")
DEFS = [
    ("frozen", "nowinsor_frozen.parquet", True),
    ("ebraw", "nowinsor_eb_frozen.parquet", True),
    ("rolling10", "nowinsor_rolling10.parquet", False),
    ("contraw", "nowinsor_continual.parquet", False),
]
LIVE_DAYS = list(range(11, 31))
SEGMENTS = list(qdm.SEGMENTS) + [
    ("S9", ("20260724", 21), ("20260728", 6), "2026-07-25T00:00:00", "2026-07-28T06:06:45"),
    ("S10", ("20260729", 4), ("20260730", 20), "2026-07-29T04:23:20", "2026-07-30T20:00:00"),
    ("S11", ("20260730", 15), ("20260731", 0), "2026-07-30T20:00:00", "2026-07-31T00:10:00"),
]


def buildTasks():
    tasks = []
    for tag, firstFile, lastFile, prodStartText, prodEndText in SEGMENTS:
        ps = datetime.datetime.fromisoformat(prodStartText)
        pe = datetime.datetime.fromisoformat(prodEndText)
        for d in LIVE_DAYS:
            dayStart = datetime.datetime(2026, 7, d)
            dayEnd = dayStart + datetime.timedelta(days=1)
            lo, hi = max(ps, dayStart), min(pe, dayEnd)
            if lo >= hi:
                continue
            warmDay = max(int(firstFile[0]), int(f"202607{d-1:02d}"))
            warmHour = firstFile[1] if warmDay == int(firstFile[0]) else 0
            endDay = min(int(lastFile[0]), int(f"202607{d:02d}"))
            endHour = lastFile[1] if endDay == int(lastFile[0]) else 23
            tasks.append((tag, (str(warmDay), warmHour), (str(endDay), endHour),
                          lo.isoformat(), hi.isoformat(), d))
    return tasks


def loadOurMemberships():
    memberships = {}
    union = set()
    for scheme, fname, static in DEFS:
        df = pl.read_parquet(SETS / fname).filter(pl.col("hot"))
        byDay = {}
        if static:
            users = set(df["user"].to_list())
            byDay[-1] = users            # engine looks up scheme 'frozen' under day -1
            for d in LIVE_DAYS:
                byDay[d] = users
        else:
            for (d,), g in df.partition_by("day", as_dict=True).items():
                if int(d) in LIVE_DAYS:
                    byDay[int(d)] = set(g["user"].to_list())
        memberships[scheme] = {"w20": byDay}
        for s in byDay.values():
            union |= s
    return memberships, union


def main():
    task = int(sys.argv[1])
    tasks = buildTasks()
    if task >= len(tasks):
        print(f"task {task} out of range ({len(tasks)} tasks)")
        return
    tag, firstFile, lastFile, psText, peText, liveDay = tasks[task]
    outDir = OUTROOT / f"task_{task:02d}_D{liveDay}_{tag}"
    qdm.OUTPUT = outDir
    qdm.CUTOFFS = ["w20"]
    qdm.DEFINITIONS = [f"{s}_w20" for s, _, _ in DEFS]
    qdm.loadMemberships = loadOurMemberships
    qdm.SEGMENTS = [(tag, firstFile, lastFile, psText, peText)]
    qdm.BBO_ROOT = Path("/path/to/toxicity/part1/out/bbo_depth_v2")
    if tag == "S11":
        qdm.DIFFS_ROOT = NODE2_DIFFS
    print(f"task {task}: live day {liveDay}, seg {tag}, files {firstFile}->{lastFile}, "
          f"emit [{psText}, {peText})", flush=True)
    result = qdm.runSegment(0)
    print(result, flush=True)


if __name__ == "__main__":
    main()
