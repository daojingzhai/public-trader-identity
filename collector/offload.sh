#!/bin/bash
set -uo pipefail
BUCKET="gs://YOUR_BUCKET"
DATA="$HOME/hl/data"
DATASET="node_order_statuses_streaming node_raw_book_diffs_streaming node_fills_streaming node_twap_statuses_streaming misc_events_streaming asset_ctxs"
LOG="$HOME/offload.log"
echo "=== offload $(date -u) ===" >> "$LOG"
for d in $DATASET; do
  [ -d "$DATA/$d" ] || continue
  find "$DATA/$d" -type f ! -name '*.zst' -mmin +15 -print0 | xargs -0 -r -P2 -n1 zstd -6 -q --rm
  while IFS= read -r -d '' f; do
    rel="${f#$DATA/}"
    gcloud storage cp "$f" "$BUCKET/$rel" >>"$LOG" 2>&1 && rm -f "$f"
  done < <(find "$DATA/$d" -name '*.zst' -print0)
done
