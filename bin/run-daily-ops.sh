#!/usr/bin/env bash
##############################################################
# run-daily-ops.sh — self-contained daily cron entry for soil-moisture ops.
#
# Pipeline (per depth, both depths by default):
#   0. Refresh GridMET (last 2 years).
#   1. Recompute normalized forcing for the trailing refresh window (overwrite).
#   2. CLEAR the stale resume-skip intermediates for the refreshed period
#      (THE critical stale-output trap — see below).
#   3. Inference (3_1) -> stitch + ensemble (3_2) -> finalize SMI + VWC (3_3).
#   4. Push products with rsync --checksum.
#
# Serialize this AFTER the streamflow job (0 0 * * *) to avoid GPU contention.
#
# THE STALE-OUTPUT TRAP: R/3_1 and R/3_2 skip work when an output file already
# exists (file.exists on the 180-stack, pred-180, center-60; the
# latest_complete_end window gate; and the ensemble dates_done filter). After a
# GridMET refresh those cached files are STALE. Step 2 deletes everything whose
# embedded date >= the refresh-from date so it is recomputed from fresh forcing.
#
# Config via env (.env or shell):
#   SM_DEPTHS        depths to run            (default: "shallow middle")
#   SM_REFRESH_DAYS  trailing days to recompute (default: 120)
#   SM_WORKERS       ensemble workers         (default: 32)
#   SM_PUSH_DEST     rsync destination        (default: fcfc-mcoapps staging)
#   CONDA_ENV_BIN    conda env bin dir        (default: .../envs/hhp-kgml-sm-ops/bin)
##############################################################
set -euo pipefail

# GPU pinning — CUDA_DEVICE_ORDER MUST be exported BEFORE CUDA_VISIBLE_DEVICES.
export CUDA_DEVICE_ORDER=PCI_BUS_ID

REPO=/home/zhoylman/hhp-kgml-soil-moisture-v1-ops
export OPS_REPO="$REPO"
cd "$REPO" || { echo "cannot cd $REPO"; exit 1; }
set -a; source .env; set +a   # HHP_OPS_DATA_ROOT, INFER_OUT_ROOT, CONDA_ENV_BIN, CUDA_*, ...

# Put the conda env on PATH (CONDA_ENV_BIN may be set in .env — sourced above).
CONDA_ENV_BIN="${CONDA_ENV_BIN:-/home/zhoylman/miniconda3/envs/hhp-kgml-sm-ops/bin}"
export PATH="$CONDA_ENV_BIN:/usr/local/bin:/usr/bin:/bin"
export PYTHON_BIN="${PYTHON_BIN:-$CONDA_ENV_BIN/python}"

LOG="$REPO/logs/daily-$(date +%Y%m%d).log"; mkdir -p "$REPO/logs"
exec > >(tee -a "$LOG") 2>&1

stamp(){ echo "[$(date '+%F %T')] $*"; }
die(){ stamp "FATAL: $*"; exit 1; }

read -r -a DEPTHS <<< "${SM_DEPTHS:-shallow middle}"
REFRESH_DAYS="${SM_REFRESH_DAYS:-120}"
WORKERS="${SM_WORKERS:-32}"
DEST="${SM_PUSH_DEST:-zhoylman@fcfc-mcoapps.cfc.umt.edu:/home/zhoylman/temp/hhp-kgml-soil-moisture/}"
INFER_OUT_ROOT_DEFAULT="${INFER_OUT_ROOT:?INFER_OUT_ROOT not set — see .env}"
# Climatology-future forcing store (shared across depths) for the lead-15 padded
# nowcast — built once by R/2_3-build-climatology-future-forcing.R.
CLIM_FUTURE_DIR="${CLIM_FUTURE_DIR:-$INFER_OUT_ROOT_DEFAULT/clim-future-forcing}"

# Per-depth writable output base. A fresh ops box (GB10) uses ONE base for both
# depths (the default). This research host has a legacy drive split — set
# SM_OUT_BASE_shallow / SM_OUT_BASE_middle in .env so each depth continues its
# existing series (shallow on ssd3, middle on ssd4) instead of recomputing.
depth_out_base(){ local var="SM_OUT_BASE_$1"; echo "${!var:-$INFER_OUT_ROOT_DEFAULT}"; }

stamp "=== soil-moisture daily ops start | depths: ${DEPTHS[*]} | refresh_days: $REFRESH_DAYS ==="

# 0) GridMET refresh  (SM_SKIP_GRIDMET=1 to reuse an already-current archive)
if [ "${SM_SKIP_GRIDMET:-0}" = 1 ]; then
  stamp "0: GridMET refresh SKIPPED (SM_SKIP_GRIDMET=1)"
else
  stamp "0: R/2_1-get-gridmet.R --years 2"
  Rscript R/2_1-get-gridmet.R --years 2 || die "2_1 gridmet"
fi

FROM="$(date -d "-${REFRESH_DAYS} days" +%F)"
stamp "refresh-from date: $FROM"

# 1) Recompute normalized forcing for the trailing window  (SM_SKIP_FORCING=1 to reuse)
if [ "${SM_SKIP_FORCING:-0}" = 1 ]; then
  stamp "1: forcing recompute SKIPPED (SM_SKIP_FORCING=1)"
else
  stamp "1: R/2_2-compute-normalized-forcing.R --from $FROM"
  Rscript R/2_2-compute-normalized-forcing.R --from "$FROM" || die "2_2 forcing"
fi

# Remove *.tif files in $1 whose embedded YYYY-MM-DD >= $FROM (lexical ISO compare).
clear_since(){
  local dir="$1" prefix="$2"
  [ -d "$dir" ] || return 0
  find "$dir" -type f -name "${prefix}*.tif" 2>/dev/null | while read -r f; do
    local d; d="$(basename "$f" | grep -oE '[0-9]{4}-[0-9]{2}-[0-9]{2}' | head -1)"
    [ -n "$d" ] || continue
    if [[ ! "$d" < "$FROM" ]]; then rm -f "$f" "${f%.tif}.log"; fi
  done
}

for depth in "${DEPTHS[@]}"; do
  OUT="$(depth_out_base "$depth")"
  export INFER_OUT_ROOT="$OUT"      # sm_ops_paths derives this depth's dirs from it
  stamp "=== depth: $depth (out base: $OUT) ==="

  # 2) CLEAR stale resume-skip intermediates for the refreshed period (THE trap)
  stamp "2[$depth]: clearing stale intermediates with date >= $FROM"
  rm -rf "$OUT/inference-stack-temp-$depth"                       # temp 180-stacks: always
  for fd in "$OUT/predictions-180-$depth"/fold_*;            do clear_since "$fd" "pred-180-";       done
  for fd in "$OUT/predictions-center60-$depth"/fold_*;       do clear_since "$fd" "pred-center60-";  done
  for fd in "$OUT/predictions-smoothed-daily-$depth"/fold_*; do clear_since "$fd" "vwc_";            done
  clear_since "$OUT/ensemble-smoothed-daily-$depth/median"  "vwc_"
  clear_since "$OUT/ensemble-smoothed-daily-$depth/iqr"     "vwc_"

  # 3) inference -> stitch+ensemble -> finalize
  stamp "3[$depth]: R/3_1 inference"
  Rscript R/3_1-run-kfold-inference.R --depth "$depth" || die "3_1 $depth"
  stamp "4[$depth]: R/3_2 stitch + ensemble (--from $FROM)"
  Rscript R/3_2-stitch-and-ensemble.R --depth "$depth" --from "$FROM" --workers "$WORKERS" || die "3_2 $depth"
  stamp "5[$depth]: R/3_3 finalize (SMI + VWC delivery)"
  Rscript R/3_3-finalize.R --depth "$depth" || die "3_3 $depth"

  # 6) nowcast for the most recent days from a single window at the latest forcing.
  #    SM_LEAD_PAD>0 = CENTERED mode: pad the window with SM_LEAD_PAD climatology-future
  #    days so today sits at band (180-LEAD), in the model's good (non-edge) regime,
  #    fixing the leading-edge wet bias (see provisional-leading-bias). Set
  #    SM_LEAD_PAD=15 in .env to ENABLE (the v1 fix). Default 0 = legacy raw-edge mode
  #    (band 180) — kept as default until the centered mode is reviewed + flipped on.
  LEAD="${SM_LEAD_PAD:-0}"
  if [ "$LEAD" -gt 0 ] 2>/dev/null; then
    stamp "6[$depth]: CENTERED nowcast (lead-$LEAD padded) inference + ensemble + SMI"
    PAD_DIR="$OUT/padded-forcing-$depth"
    T=$(FORCING_REAL_DIR="$FORCING_NORM_DIR" CLIM_FUTURE_DIR="$CLIM_FUTURE_DIR" PAD_DIR="$PAD_DIR" \
        SM_LEAD_PAD="$LEAD" Rscript R/lead15_build_padded_forcing.R | tail -1) || die "lead-$LEAD pad assemble $depth"
    stamp "   padded window ends $(date -d "$T +$LEAD days" +%F 2>/dev/null || echo "T+$LEAD"); target T=$T (band $((180-LEAD)))"
    FORCING_NORM_DIR="$PAD_DIR" Rscript R/3_1-run-kfold-inference.R --depth "$depth" --leading || die "3_1 leading $depth"
    FORCING_NORM_DIR="$PAD_DIR" Rscript R/3_2-stitch-and-ensemble.R --depth "$depth" --leading || die "3_2 leading $depth"
    SM_TIMESCALES="${SM_TIMESCALES:-1}" Rscript R/3_3-finalize.R --depth "$depth" --provisional --date "$T" \
        || stamp "3_3 provisional $depth (non-fatal)"
    rm -rf "$PAD_DIR"   # scratch; rebuilt fresh each run
  else
    stamp "6[$depth]: legacy raw-edge nowcast (SM_LEAD_PAD=0)"
    Rscript R/3_1-run-kfold-inference.R --depth "$depth" --leading      || die "3_1 leading $depth"
    Rscript R/3_2-stitch-and-ensemble.R --depth "$depth" --leading      || die "3_2 leading $depth"
    Rscript R/3_3-finalize.R            --depth "$depth" --provisional  || stamp "3_3 provisional $depth (non-fatal)"
  fi
done

# 6) Push delivery products via bin/push-to-fileserver.sh (mirrors streamflow).
#    Default = SMI only (latest + dated archive) to keep the file server light;
#    set SM_PUSH_VWC=1 to also send the VWC COGs. Non-fatal: products stay on
#    local disk if the push fails.
if [ "${SM_SKIP_PUSH:-0}" = 1 ]; then
  stamp "6: push SKIPPED (SM_SKIP_PUSH=1) — products on local disk only"
  exit 0
fi
stamp "6: push SMI products -> $DEST"
push_ok=1
PUSH_ARGS=(); [ "${SM_PUSH_VWC:-0}" = 1 ] && PUSH_ARGS+=(--include-vwc)
for depth in "${DEPTHS[@]}"; do
  INFER_OUT_ROOT="$(depth_out_base "$depth")" \
    bash bin/push-to-fileserver.sh --dest "$DEST" --depth "$depth" "${PUSH_ARGS[@]}" || push_ok=0
done
if [ "$push_ok" = 1 ]; then stamp "push OK"; else stamp "push had FAILURES (non-fatal — products are on local disk)"; fi

stamp "=== soil-moisture daily ops done ==="
