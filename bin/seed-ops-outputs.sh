#!/usr/bin/env bash
##############################################################
# seed-ops-outputs.sh — one-time seed of a fresh isolated INFER_OUT_ROOT
# (the writable ops-outputs sibling) so the daily pipeline continues from the
# drop's finalized baseline instead of recomputing 40 years.
#
# Seeds only the RECENT tail (tens of GB), pulled read-only from the research
# dirs + the drop. After this, point .env's INFER_OUT_ROOT/GRIDMET_OUT_DIR/
# FORCING_NORM_DIR at ops-outputs and run bin/run-daily-ops.sh with SM_WINDOW_FROM.
#
# Seeds:
#   1. gridmet/<var>_raw    <- drop gridmet seed (2_1 merges last 5yr)
#   2. historical-forcing-data-normalized  <- last FORCING_SEED_DAYS (>=180+buffer)
#   3. predictions-center60-<depth>/fold_* <- last CENTER_SEED_WINDOWS (stitch neighbours)
#   4. ensemble-smoothed-daily-<depth>/{median,iqr} <- last ENSEMBLE_SEED_DAYS from
#      the drop history (establishes the finalized edge for stitch/ensemble/leading)
#
# Usage: bin/seed-ops-outputs.sh [OPS_OUTPUTS_DIR]   (default below)
##############################################################
set -euo pipefail

OUT="${1:-/data/ssd3/hhp-kgml-soil-moisture-ops-outputs}"
DROP="${HHP_OPS_DATA_ROOT:-/data/ssd3/hhp-kgml-soil-moisture-ops-data}"
RES_FORCING=/data/ssd4/soil-moisture-ml-inference/inference-rasters/historical-forcing-data-normalized
FORCING_SEED_DAYS="${FORCING_SEED_DAYS:-260}"      # >= 180 (window) + margin
CENTER_SEED_WINDOWS="${CENTER_SEED_WINDOWS:-8}"    # recent center-60 windows per fold
ENSEMBLE_SEED_DAYS="${ENSEMBLE_SEED_DAYS:-260}"    # recent finalized ensemble tail
DEPTHS=(shallow middle)

depth_research_base(){ case "$1" in shallow) echo /data/ssd3/soil-moisture-ml-inference;; middle) echo /data/ssd4/soil-moisture-ml-inference;; esac; }
say(){ echo "[seed] $*"; }

say "ops-outputs: $OUT | drop: $DROP"
mkdir -p "$OUT"

# 1. GridMET seed (raw annual files; R/2_1 merges last 5yr on first daily run)
if [ -d "$DROP/gridmet" ]; then
  mkdir -p "$OUT/gridmet"; cp -rn "$DROP/gridmet/." "$OUT/gridmet/"
  say "gridmet seed: $(du -sh "$OUT/gridmet" | cut -f1)"
else
  say "WARN: no gridmet seed in drop ($DROP/gridmet)"
fi

# 2. Recent forcing (depth-agnostic)
mkdir -p "$OUT/historical-forcing-data-normalized"
ls "$RES_FORCING"/normalized-data-*.tif | sort | tail -n "$FORCING_SEED_DAYS" | while read -r f; do
  cp -n "$f" "$OUT/historical-forcing-data-normalized/"
done
say "forcing seed: $(ls "$OUT/historical-forcing-data-normalized" | wc -l) days (last $FORCING_SEED_DAYS)"

# 3. Recent center-60 (stitch neighbours) per depth/fold
for depth in "${DEPTHS[@]}"; do
  src="$(depth_research_base "$depth")/predictions-center60-$depth"
  [ -d "$src" ] || { say "WARN: no center-60 for $depth ($src)"; continue; }
  for fold in "$src"/fold_*; do
    fn=$(basename "$fold"); dst="$OUT/predictions-center60-$depth/$fn"; mkdir -p "$dst"
    ls "$fold"/pred-center60-*.tif | sort | tail -n "$CENTER_SEED_WINDOWS" | while read -r f; do cp -n "$f" "$dst/"; done
  done
  say "center-60 $depth: last $CENTER_SEED_WINDOWS windows/fold"
done

# 4. Recent ensemble tail from the DROP history (sets the finalized edge)
for depth in "${DEPTHS[@]}"; do
  for kind in median iqr; do
    src="$DROP/inference-history/$depth/$kind"; dst="$OUT/ensemble-smoothed-daily-$depth/$kind"
    [ -d "$src" ] || { say "WARN: no drop history $depth/$kind"; continue; }
    mkdir -p "$dst"
    ls "$src"/vwc_*.tif | sort | tail -n "$ENSEMBLE_SEED_DAYS" | while read -r f; do cp -n "$f" "$dst/"; done
  done
  say "ensemble $depth: seeded last $ENSEMBLE_SEED_DAYS days (finalized edge = $(ls "$OUT/ensemble-smoothed-daily-$depth/median" 2>/dev/null | grep -oE '[0-9]{4}-[0-9]{2}-[0-9]{2}' | sort | tail -1))"
done

say "DONE. Next: point .env at $OUT (INFER_OUT_ROOT/GRIDMET_OUT_DIR/FORCING_NORM_DIR), set SM_WINDOW_FROM, drop SM_OUT_BASE_* overrides; then bin/run-daily-ops.sh"
echo "[seed] total ops-outputs size: $(du -sh "$OUT" | cut -f1)"
