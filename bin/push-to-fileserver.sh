#!/usr/bin/env bash
# Sync soil-moisture delivery COGs to a remote file server via rsync over SSH.
# Mirrors hhp-kgml-streamflow-ops/bin/push-to-fileserver.sh.
#
# Defaults push ONLY the SMI products (keep the file server light):
#   products-<depth>/smi/{smi_YYYY-MM-DD.tif (archive), smi_latest.tif}
#   products-<depth>/smi-provisional/{...}                (mirrored, --delete)
#
# Opt-in:
#   --include-vwc   also push the raw VWC median/IQR COGs (final + provisional)
#
# Usage:
#   INFER_OUT_ROOT=... bin/push-to-fileserver.sh --dest user@host:path/ \
#                      --depth shallow|middle [--include-vwc] [--dry-run]
#
# NOTE: do NOT use --append/--append-verify — they skip changed-but-smaller and
# corrupt changed-but-larger files. Plain rsync + --checksum compares content.
set -euo pipefail

DEST=""; DEPTH="shallow"; DRY_RUN=0; INCLUDE_VWC=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest)        DEST="$2"; shift 2 ;;
    --depth)       DEPTH="$2"; shift 2 ;;
    --include-vwc) INCLUDE_VWC=1; shift ;;
    --dry-run)     DRY_RUN=1; shift ;;
    -h|--help)     grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)             echo "Unknown arg: $1"; exit 2 ;;
  esac
done
[[ -z "$DEST" ]] && { echo "error: --dest required (user@host:path/)"; exit 2; }
[[ -z "${INFER_OUT_ROOT:-}" ]] && { echo "error: INFER_OUT_ROOT not set (source .env)"; exit 2; }
[[ "${DEST: -1}" != "/" ]] && DEST="${DEST}/"

PROD="${INFER_OUT_ROOT}/products-${DEPTH}"
REMOTE_BASE="${DEST#*:}"   # path part after user@host: (used to mkdir -p remotely)
# BatchMode + ConnectTimeout: fail fast (never hang) in an unattended run.
# NB: do NOT use --mkpath — the file server's rsync (3.1.3) doesn't support it.
# Create remote dirs via --rsync-path "mkdir -p … && rsync" (works on old rsync).
RSYNC_OPTS=(-avh --checksum --partial -e "ssh -o BatchMode=yes -o ConnectTimeout=15")
[[ "$DRY_RUN" -eq 1 ]] && RSYNC_OPTS+=(--dry-run)

echo "=== push-to-fileserver (soil moisture) ==="
echo "  dest: $DEST | depth: $DEPTH | include-vwc: $INCLUDE_VWC | dry-run: $DRY_RUN"

push_dir() {  # $1 = product subdir, $2 = extra rsync args...
  local sub="$1"; shift
  local src="$PROD/$sub"
  if [[ -d "$src" ]]; then
    local remote="${REMOTE_BASE}${DEPTH}/$sub/"
    echo "[push] $src -> ${DEST}${DEPTH}/$sub/"
    rsync "${RSYNC_OPTS[@]}" --rsync-path="mkdir -p '${remote}' && rsync" "$@" "$src/" "${DEST}${DEPTH}/$sub/"
  else
    echo "  SKIP (not present): $src"
  fi
}

# ---- SMI at every timescale (smi-1d, smi-7d, smi-15d, smi-30d) -------------
# Final dirs = append-only archive + latest; provisional dirs = mirror (--delete
# so graduated days drop). smi-*d matches only final (provisional ends in 'l').
shopt -s nullglob
for dir in "$PROD"/smi-*d;             do push_dir "$(basename "$dir")";          done
for dir in "$PROD"/smi-*d-provisional; do push_dir "$(basename "$dir")" --delete; done
shopt -u nullglob

# ---- VWC median/IQR (opt-in) ----------------------------------------------
if [[ "$INCLUDE_VWC" -eq 1 ]]; then
  push_dir vwc-median; push_dir vwc-iqr
  push_dir vwc-median-provisional --delete; push_dir vwc-iqr-provisional --delete
fi

echo "=== push complete ($DEPTH) ==="
