#!/usr/bin/env bash
##############################################################
# backfill-history.sh — bring the historical VWC ensemble (the SMI climatology
# baseline) up to a current run, then write it into the ops-data drop.
#
# One-time / occasional catch-up job (NOT the daily cron). Steps:
#   A. Refresh GridMET to present (the archive was stale).
#   B. Recompute/extend normalized forcing over the affected range.
#   C. Per depth: run k-fold inference for the new windows (auto-resume extends
#      the research outputs in place — shallow on ssd3, middle on ssd4).
#   D. Per depth: stitch + ensemble the new dates (Gaussian blend continues from
#      the existing neighbour chunks).
#   E. Copy the NEW ensemble median/iqr into the drop's inference-history/<depth>
#      and regenerate manifest.json so the drop stays consistent.
#
# Runs on the 48GB GPU (index 1) at full tile/chunk. LONG job (hours).
#
# Usage:
#   bin/backfill-history.sh --dry-run      # print the plan (gridmet/forcing/windows), no compute
#   bin/backfill-history.sh                # do it
#
# Env overrides: DROP, GPU, FORCING_RECOMPUTE_FROM, SM_DEPTHS, PYTHON_BIN
##############################################################
set -euo pipefail

REPO=/home/zhoylman/hhp-kgml-soil-moisture-v1-ops
export OPS_REPO="$REPO"; cd "$REPO"
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1

DROP="${DROP:-/data/ssd3/hhp-kgml-soil-moisture-ops-data}"
GRIDMET_ARCHIVE=/data/ssd2/gridmet
FORCING_DIR=/data/ssd4/soil-moisture-ml-inference/inference-rasters/historical-forcing-data-normalized
FORCING_RECOMPUTE_FROM="${FORCING_RECOMPUTE_FROM:-2024-07-01}"   # covers earliest gap window's 180d history
read -r -a DEPTHS <<< "${SM_DEPTHS:-shallow middle}"
PY="${PYTHON_BIN:-/home/zhoylman/miniconda3/envs/gpu-ml/bin/python}"
export PYTHON_BIN="$PY"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU:-1}"          # 48GB RTX 6000 Ada
unset INFER_TILE INFER_SEQ_CHUNK_PX PYTORCH_CUDA_ALLOC_CONF   # full-size on the big card

# per-depth research output base (matches sm_ops_paths layout)
depth_base(){ case "$1" in shallow) echo /data/ssd3/soil-moisture-ml-inference;; middle) echo /data/ssd4/soil-moisture-ml-inference;; esac; }

stamp(){ echo "[$(date '+%F %T')] $*"; }
last_date(){ ls "$1" 2>/dev/null | grep -oE '[0-9]{4}-[0-9]{2}-[0-9]{2}' | sort | tail -1; }

stamp "=== backfill plan ==="
echo "  drop:        $DROP"
echo "  gridmet:     $GRIDMET_ARCHIVE (last pr: $(last_date <(tr ',' '\n' < $GRIDMET_ARCHIVE/gridmet_pr_time.csv) 2>/dev/null || tail -1 $GRIDMET_ARCHIVE/gridmet_pr_time.csv))"
echo "  forcing dir: $FORCING_DIR (last: $(last_date $FORCING_DIR))"
echo "  recompute forcing from: $FORCING_RECOMPUTE_FROM"
echo "  GPU index:   ${GPU:-1} (48GB)"
for depth in "${DEPTHS[@]}"; do
  base="$(depth_base "$depth")"
  echo "  [$depth] last ensemble: $(last_date "$base/ensemble-smoothed-daily-$depth/median") | last center-60: $(last_date "$base/predictions-center60-$depth/fold_1") | out base: $base"
done

if [ "$DRY" = 1 ]; then stamp "dry-run only — exiting before compute."; exit 0; fi

if [ ! -f "$DROP/.ready" ]; then
  echo "ERROR: drop not ready ($DROP/.ready missing). Build it first (bin/build-ops-data-drop.sh)."; exit 1
fi

# ---- A. refresh GridMET to present ----------------------------------------
if [ "${BACKFILL_SKIP_GRIDMET:-0}" = 1 ]; then
  stamp "A: GridMET refresh SKIPPED (BACKFILL_SKIP_GRIDMET=1)"
else
  stamp "A: GridMET refresh -> $GRIDMET_ARCHIVE"
  GRIDMET_OUT_DIR="$GRIDMET_ARCHIVE" INFER_OUT_ROOT="$(depth_base shallow)" \
    Rscript R/2_1-get-gridmet.R --years 2
fi

# ---- B. recompute/extend forcing ------------------------------------------
if [ "${BACKFILL_SKIP_FORCING:-0}" = 1 ]; then
  stamp "B: forcing recompute SKIPPED (BACKFILL_SKIP_FORCING=1)"
else
  stamp "B: forcing recompute from $FORCING_RECOMPUTE_FROM -> $FORCING_DIR"
  HHP_OPS_DATA_ROOT="$DROP" GRIDMET_OUT_DIR="$GRIDMET_ARCHIVE" \
    INFER_OUT_ROOT="$(depth_base shallow)" FORCING_NORM_DIR="$FORCING_DIR" \
    Rscript R/2_2-compute-normalized-forcing.R --from "$FORCING_RECOMPUTE_FROM"
fi

# ---- C/D. per-depth inference + stitch + ensemble (auto-resume extends) ----
for depth in "${DEPTHS[@]}"; do
  base="$(depth_base "$depth")"
  gap_start="$(date -d "$(last_date "$base/ensemble-smoothed-daily-$depth/median") +1 day" +%F)"
  stamp "C[$depth]: inference (auto-resume) | gap_start=$gap_start | out=$base"
  HHP_OPS_DATA_ROOT="$DROP" INFER_OUT_ROOT="$base" FORCING_NORM_DIR="$FORCING_DIR" DEPTH_FLAG="$depth" \
    Rscript R/3_1-run-kfold-inference.R --depth "$depth"
  stamp "D[$depth]: stitch + ensemble from $gap_start"
  HHP_OPS_DATA_ROOT="$DROP" INFER_OUT_ROOT="$base" FORCING_NORM_DIR="$FORCING_DIR" DEPTH_FLAG="$depth" \
    Rscript R/3_2-stitch-and-ensemble.R --depth "$depth" --from "$gap_start" --workers "${BACKFILL_WORKERS:-32}"
done

# ---- E. copy NEW ensemble into the drop + regen manifest -------------------
for depth in "${DEPTHS[@]}"; do
  base="$(depth_base "$depth")"
  for kind in median iqr; do
    src="$base/ensemble-smoothed-daily-$depth/$kind"
    dst="$DROP/inference-history/$depth/$kind"; mkdir -p "$dst"
    stamp "E[$depth/$kind]: syncing into drop"
    rsync -a --checksum "$src/" "$dst/"
  done
done
stamp "E: regenerating manifest over $DROP"
"$PY" bin/_build_manifest.py "$DROP"
touch "$DROP/.ready"
stamp "=== backfill complete; drop history is current ==="
echo "verify: HHP_OPS_DATA_ROOT=$DROP $PY bin/verify-data-drop-manifest.py"
