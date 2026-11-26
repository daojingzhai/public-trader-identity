"""Path A: production-engine replay for placebo cohorts, batched.

The engine (quote_depth_multi) keeps one price tree per scheme and touches every tree on every
order event, so its cost is O(events x schemes): 201 cohorts in one pass would be ~20x the
10-scheme grid replay. Instead the cohorts are split into batches of BATCH_SIZE and each batch
is replayed by the *unmodified* engine, so placebo features come out of exactly the code that
produced the paper's real-cohort features -- no reimplementation anywhere.

Sizing follows measurement, not habit: the engine is single-threaded (elapsed == TotalCPU) and
peaks near 11 GB, so tasks request 2 cores and 48 GB and pack ~375-deep against the 1,000-CPU
QOS ceiling instead of ~8-deep at the old 16-core/128 GB shape. Batching to 25 also amortises
the BBO tape read, which is what a batch of 1 would pay 25 times over.

Usage: a1d_replay_placebo.py <CUT> <BATCH> <TASK_INDEX>
Output: r735_qd_placebo/{CUT}_b{BATCH}/task_NN_D{day}_{seg}/
"""
import datetime
import os
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, "/path/to/toxicity/r729_big/code")
sys.path.insert(0, "/path/to/toxicity/code")
import quote_depth_multi as qdm

CUT, BATCH, TASK = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
BATCH_SIZE = 25
P2 = Path(os.environ.get("R731_P2", "/path/to/scratch/r732_part2"))
OUTROOT = P2.parent / "r735_qd_placebo" / f"{CUT}_b{BATCH:02d}"
LIVE_DAYS = list(range(11, 28))          # fit 11-20 + eval 21-27; July 29-30 omitted
SEGMENTS = [
    ("S4", ("20260710", 0), ("20260715", 8), "2026-07-10T00:00:00", "2026-07-15T08:52:50"),
    ("S5", ("20260715", 9), ("20260716", 13), "2026-07-15T09:00:00", "2026-07-16T13:58:52"),
    ("S6", ("20260716", 14), ("20260716", 18), "2026-07-16T14:00:00", "2026-07-16T18:06:14"),
    ("S7a", ("20260716", 19), ("20260720", 17), "2026-07-16T19:00:00", "2026-07-20T17:57:25"),
    ("S7b", ("20260720", 18), ("20260720", 20), "2026-07-20T18:00:00", "2026-07-20T20:57:56"),
    ("S7c", ("20260720", 21), ("20260720", 22), "2026-07-20T21:00:00", "2026-07-20T22:08:04"),
    ("S8", ("20260720", 23), ("20260725", 0), "2026-07-20T23:00:00", "2026-07-25T00:00:00"),
    ("S9", ("20260724", 21), ("20260728", 6), "2026-07-25T00:00:00", "2026-07-28T06:06:45"),
]


def cohortsInBatch():
    """The BATCH_SIZE cohorts this task replays; draw -1 (the real cohort) leads batch 0."""
    real = (pl.read_parquet(P2 / "sets10" / f"{CUT}.parquet")
            .filter(pl.col("hot")).select("user").with_columns(draw=pl.lit(-1, dtype=pl.Int64)))
    draws = pl.read_parquet(P2 / "placebo_sets10" / f"{CUT}.parquet").select("draw", "user")
    allDraws = [-1] + sorted(d for d in draws["draw"].unique().to_list())
    mine = allDraws[BATCH * BATCH_SIZE:(BATCH + 1) * BATCH_SIZE]
    members = {}
    for d in mine:
        src = real if d == -1 else draws.filter(pl.col("draw") == d)
        members[f"c{d}" if d >= 0 else "creal"] = set(src["user"].to_list())
    return members


MEMBERS = cohortsInBatch()
DEFS = sorted(MEMBERS)


def buildTasks():
    tasks = []
    for tag, firstFile, lastFile, psText, peText in SEGMENTS:
        ps = datetime.datetime.fromisoformat(psText)
        pe = datetime.datetime.fromisoformat(peText)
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
    """Static cohort membership: every cohort is fixed for the whole window."""
    memberships, union = {}, set()
    for scheme in DEFS:
        users = MEMBERS[scheme]
        byDay = {-1: users}
        for d in LIVE_DAYS:
            byDay[d] = users
        memberships[scheme] = {"w20": byDay}
        union |= users
    return memberships, union


def main():
    tasks = buildTasks()
    if TASK >= len(tasks):
        print(f"task {TASK} out of range ({len(tasks)} tasks)")
        return
    tag, firstFile, lastFile, psText, peText, liveDay = tasks[TASK]
    outDir = OUTROOT / f"task_{TASK:02d}_D{liveDay}_{tag}"
    qdm.OUTPUT = outDir
    qdm.CUTOFFS = ["w20"]
    qdm.DEFINITIONS = [f"{s}_w20" for s in DEFS]
    qdm.loadMemberships = loadOurMemberships
    qdm.SEGMENTS = [(tag, firstFile, lastFile, psText, peText)]
    qdm.BBO_ROOT = Path("/path/to/toxicity/part1/out/bbo_depth_v2")
    print(f"{CUT} batch {BATCH}: {len(DEFS)} cohorts, task {TASK} -> {outDir}", flush=True)
    result = qdm.runSegment(0)      # runSegment, not main(): main() parses argv
    print(result, flush=True)


if __name__ == "__main__":
    main()
