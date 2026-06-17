#!/usr/bin/env bash
##############################################################
# build-ops-data-drop.sh
#
# Assemble the read-only soil-moisture ops data drop on the RESEARCH host.
# Mirrors hhp-kgml-streamflow-ops/bin/build-ops-data-drop.sh: stage -> manifest
# -> atomic rename, preserving <drop>.previous for one-step rollback.
#
# The drop is the authoritative, portable host for everything ops needs:
#   weights/<depth>/fold_<N>/model.pt          (10 folds x 2 depths)
#   config/min-max-definitions/*.csv           (pretrain scalers, depth-agnostic)
#   config/band-order.json                     (frozen 61-band forcing order)
#   config/smoothing-params.json               (keep_len/stride/sigma/timesteps)
#   static/rasters/*                           (31 raw 4km static rasters)
#   static/static-data-stack/static_aligned_stack.tif  (33-band aligned stack)
#   examples/normalized-data-*.tif             (one forcing tif: band schema ref)
#   inference-history/<depth>/{median,iqr}/    (ENSEMBLE ONLY — SMI climatology
#                                               baseline; NOT per-fold intermediates)
#   manifest.json                              (sha256 of every file)
#
# Storage note: by design we copy ONLY the ensemble for history (~63 GB/depth),
# never the per-fold center-60 / smoothed / 180-band intermediates, so the drop
# stays small for the GB10 port.
#
# Usage:  bin/build-ops-data-drop.sh [DROP_ROOT]
#   DROP_ROOT defaults to /data/ssd3/hhp-kgml-soil-moisture-ops-data
##############################################################
set -euo pipefail

DROP_ROOT="${1:-/data/ssd3/hhp-kgml-soil-moisture-ops-data}"
SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---- research-side source locations ----------------------------------------
RESEARCH_DATA=/data/ssd2/soil-moisture-ml
RESEARCH_INFER=/data/ssd3/soil-moisture-ml-inference
RESEARCH_FORCING=/data/ssd4/soil-moisture-ml-inference/inference-rasters
DEPTHS=(shallow middle)

STAGE="${DROP_ROOT}.staging-$$"
echo "[drop] staging at: $STAGE"
rm -rf "$STAGE"
mkdir -p "$STAGE"/{weights,config/min-max-definitions,static/rasters,static/static-data-stack,examples,inference-history}

# ---- weights ---------------------------------------------------------------
for depth in "${DEPTHS[@]}"; do
  root="$RESEARCH_DATA/results-kfold-$depth"
  if [ ! -d "$root" ]; then echo "[drop] WARN: no weights dir for $depth ($root)"; continue; fi
  for fold in $(seq 1 10); do
    src="$(find "$root" -maxdepth 1 -type d -name "fold_${fold}_*" -printf '%T@ %p\n' \
           | sort -rn | head -1 | awk '{print $2}')"
    if [ -z "$src" ] || [ ! -f "$src/model.pt" ]; then
      echo "[drop] WARN: $depth fold_$fold model.pt not found"; continue
    fi
    mkdir -p "$STAGE/weights/$depth/fold_$fold"
    cp "$src/model.pt" "$STAGE/weights/$depth/fold_$fold/model.pt"
  done
  echo "[drop] weights/$depth: $(find "$STAGE/weights/$depth" -name model.pt | wc -l)/10 folds"
done

# ---- config: scalers (pretrain, depth-agnostic) ----------------------------
cp "$RESEARCH_DATA/min-max-definitions/seq-min-max-definitions-pretrain.csv"    "$STAGE/config/min-max-definitions/"
cp "$RESEARCH_DATA/min-max-definitions/static-min-max-definitions-pretrain.csv" "$STAGE/config/min-max-definitions/"

# ---- config: frozen 61-band order (authoritative — read from an example tif)-
EXAMPLE_TIF="$(ls -1 "$RESEARCH_FORCING/historical-forcing-data-normalized"/normalized-data-*.tif | tail -1)"
Rscript -e '
  suppressPackageStartupMessages({library(terra); library(jsonlite)})
  a <- commandArgs(trailingOnly=TRUE)
  r <- rast(a[1]); n <- names(r)
  stopifnot(length(n) == 61L)
  obj <- list(n_bands=length(n),
              source=basename(a[1]),
              note="Frozen model input channel order. Inference forcing GeoTIFFs MUST match this exactly.",
              bands=data.frame(index=seq_along(n), name=n))
  write_json(obj, a[2], auto_unbox=TRUE, pretty=TRUE)
' "$EXAMPLE_TIF" "$STAGE/config/band-order.json"
echo "[drop] froze 61-band order from $(basename "$EXAMPLE_TIF")"

# ---- config: smoothing params (single source of truth) ---------------------
cat > "$STAGE/config/smoothing-params.json" <<'JSON'
{
  "note": "Temporal-Gaussian stitch parameters. Mirrors R/sm_smoothing_utils.R.",
  "timesteps": 180,
  "keep_len": 60,
  "stride_days": 30,
  "sigma_days": 12,
  "overlap_days": 30,
  "center_bands": [61, 120],
  "ensemble_quantiles": [0.25, 0.5, 0.75]
}
JSON

# ---- static rasters + aligned stack ----------------------------------------
cp -r "$RESEARCH_DATA/static-data-rasters/." "$STAGE/static/rasters/"
cp "$RESEARCH_FORCING/static-data-stack/static_aligned_stack.tif" "$STAGE/static/static-data-stack/"
echo "[drop] static: $(find "$STAGE/static/rasters" -name '*.tif' | wc -l) rasters + aligned stack"

# ---- example forcing tif (band schema reference) ---------------------------
cp "$EXAMPLE_TIF" "$STAGE/examples/"

# ---- GridMET seed: last N years of RAW annual files (NOT the 300GB merged) --
# Lets a fresh ops box bootstrap without re-downloading years of history: copy
# this seed into $GRIDMET_OUT_DIR/<var>_raw/ then run R/2_1 (merges last 5yr).
GRIDMET_SEED_YEARS="${GRIDMET_SEED_YEARS:-5}"
GRIDMET_ARCHIVE="${GRIDMET_ARCHIVE:-/data/ssd2/gridmet}"
gm_vars=(bi fm100 fm1000 pet pr srad tmmn tmmx vpd)
if [ -d "$GRIDMET_ARCHIVE" ]; then
  mkdir -p "$STAGE/gridmet"
  cur_year="$(date +%Y)"; first_year=$(( cur_year - GRIDMET_SEED_YEARS + 1 ))
  for v in "${gm_vars[@]}"; do
    raw="$GRIDMET_ARCHIVE/${v}_raw"
    [ -d "$raw" ] || { echo "[drop] WARN: no $raw for gridmet seed"; continue; }
    mkdir -p "$STAGE/gridmet/${v}_raw"
    for y in $(seq "$first_year" "$cur_year"); do
      f="$raw/${v}_${y}.nc"; [ -f "$f" ] && cp "$f" "$STAGE/gridmet/${v}_raw/"
    done
  done
  echo "[drop] gridmet seed: last $GRIDMET_SEED_YEARS yr of raw annual files ($(du -sh "$STAGE/gridmet" 2>/dev/null | cut -f1))"
else
  echo "[drop] WARN: gridmet archive $GRIDMET_ARCHIVE missing — no seed."
fi

# ---- inference history: ENSEMBLE ONLY (median + iqr) -----------------------
# Depths may live on different drives (shallow -> ssd3, middle -> ssd4), so
# search both research inference roots for each depth's ensemble.
ENSEMBLE_ROOTS=(/data/ssd3/soil-moisture-ml-inference /data/ssd4/soil-moisture-ml-inference)
for depth in "${DEPTHS[@]}"; do
  src=""
  for root in "${ENSEMBLE_ROOTS[@]}"; do
    cand="$root/ensemble-smoothed-daily-$depth"
    if [ -d "$cand/median" ] && [ -d "$cand/iqr" ]; then src="$cand"; break; fi
  done
  if [ -n "$src" ]; then
    mkdir -p "$STAGE/inference-history/$depth"
    echo "[drop] copying $depth ensemble history (this is the big one)…"
    cp -r "$src/median" "$STAGE/inference-history/$depth/median"
    cp -r "$src/iqr"    "$STAGE/inference-history/$depth/iqr"
    echo "[drop] inference-history/$depth: $(find "$STAGE/inference-history/$depth/median" -name '*.tif' | wc -l) median days"
  else
    echo "[drop] WARN: $depth ensemble history missing ($src)."
    echo "[drop]       The $depth SMI climatology baseline will be ABSENT until"
    echo "[drop]       a full $depth historical inference run is completed."
  fi
done

# ---- manifest --------------------------------------------------------------
REPO_COMMIT=""   # this repo never runs git; pass a tag here if you track one
python3 "$SELF_DIR/_build_manifest.py" "$STAGE" "$REPO_COMMIT"

# ---- atomic swap + rollback ------------------------------------------------
if [ -d "$DROP_ROOT" ]; then
  rm -rf "${DROP_ROOT}.previous"
  mv "$DROP_ROOT" "${DROP_ROOT}.previous"
  echo "[drop] previous drop preserved at ${DROP_ROOT}.previous"
fi
mv "$STAGE" "$DROP_ROOT"
touch "$DROP_ROOT/.ready"
echo "[drop] DONE -> $DROP_ROOT"
echo "[drop] verify with: HHP_OPS_DATA_ROOT=$DROP_ROOT python bin/verify-data-drop-manifest.py"
