# Public Trader Identity

Core code and paper for Daojing Zhai (2026), *Public Trader Identity: Adverse Selection and Return
Predictability* ([SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7234658),
[PDF](paper/Zhai_2026_Public_Trader_Identity.pdf)).

## Data

- July 2026 Level-4 data, ten Hyperliquid perpetual markets, July 1–31, 2026:
  Zenodo [10.5281/zenodo.24563234](https://doi.org/10.5281/zenodo.24563234) (`SCHEMA.md` and
  `read_data.py` in the record document the files).
- December 2025 Level-4 data (BTC, ETH, SOL) by Albers, Cucuringu, Howison and Shestopaloff:
  Zenodo [10.5281/zenodo.18184441](https://doi.org/10.5281/zenodo.18184441), used in Appendix C.

## Pipeline, in run order

```
collector/   hl-node.service, offload.sh, offload.cron    the node as run and its hourly offload

src/stage0_raw/
  hlio.py                 readers for the raw node streams (block envelopes -> records)
  01_bbo_v2.py            book replay from raw diffs -> block-close BBO tape, oracle validity gate
  01_depth_v3.py          same replay -> near-touch depth tape
  02_fills_v2.py          fills, maker/taker legs paired per trade
  03_markouts_v2.py       taker order events with markouts at the horizon grid (events_v2)
  quote_depth_multi.py    per-wallet quote replay -> wallet-owned resting depth

src/part1/
  a3_cont_scores.py       wallet toxicity scores (raw and peer-adjusted), frozen and rolling
  a4_sets10.py            score-set membership files (D10/D20 cuts)
  s2_exhibits_3c.py       score persistence and markout-by-score statistics (Figure 2)
  s71_decile_table.py     decile table inputs (Table 2)

src/part2/
  s19_3c.py               runs quote_depth_multi over the live days for the tracked wallets
  s12_v3.py               public feature panel and forward-return targets, 100 ms grid
  b1_panels10.py          identity feature panels for every score setting
  b2_grams10.py           Gram matrices per coin-day
  e4_grid_r3_grams.py     re-expresses the grams in the paper's specification (R3)
  c1_fit_grid.py          ridge / elastic-net fits, fit July 11-20, evaluate July 21-30 (Table 4)
  d1_dropone.py           drop-one decomposition of the identity gain (Table 3, Figure 4)

src/part3/
  d2_qtoggle.py           identity increment at order arrival, with and without the side toggle (Table 7)

src/robust/              robustness checks
  s12_v3_embargo*.py, b1_panels10_embargo*.py, c5_embargo_fit*.py, c6_gbt_embargo.py,
  c8_embargo_collect.py   feature embargo at 200 ms and 300 ms, ridge and GBT (Table 8)
  a1d_replay_placebo.py, e2_placebo_panels.py, e1_placebo_blockres.py, e3_placebo_r3.py,
  e1b_placebo_solve_fixed.py   block-resolution placebo: 200 random cohorts replayed through the
                          same engine, rank p-value of the real cohort's increment (Table 6)

src/dec2025/             Appendix C on the public December 2025 data
  zenodo_io.py            readers for the December archive
  decode_timing_hour.py   timing anchors for book diffs from statuses and trades
  clean_timing_day.py + lnds.cpp     monotone timing, uncertainty gates
  replay_book.py + replay_book.cpp   block-by-block replay -> gate-valid BBO/depth tape

paper/       Zhai_2026_Public_Trader_Identity.pdf, Appendix_dec25.pdf
```

Each script's docstring states its inputs, outputs and parameters. Research code as run on a Slurm
cluster: roots appear as `/path/to/scratch/…` and `/path/to/toxicity/…` and must be set first.
Python 3.12 with polars, numpy, zstandard, orjson (lightgbm only for the GBT check in the paper);
`g++ -O3 -shared -fPIC` builds the two `.cpp` files in `dec2025/`.

MIT license for the code; the data carry their own licenses (CC BY 4.0 for the July 2026 record).
