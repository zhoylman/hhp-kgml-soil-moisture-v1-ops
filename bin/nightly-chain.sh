#!/usr/bin/env bash
# Nightly GPU chain — runs all GPU jobs in SEQUENCE on device 0 so none ever
# contend for the card. Each step is independent (a failure is logged but does
# not block the next), and because they run one-after-another the GPU is always
# free for the next.
#
# Order: streamflow-ops -> soil-moisture -> original HHP. The original HHP run
# (~7h) is placed LAST so it doesn't delay soil-moisture (which we want ready by
# early morning); soil-moisture runs second so it finishes ~05:00 rather than
# ~midday. (Reordered 2026-06-03 after the first chained run showed the 7h HHP
# job was anchoring soil-moisture's start to ~09:00.)
#
# Single cron entry: 0 23 * * * /home/zhoylman/hhp-kgml-soil-moisture-v1-ops/bin/nightly-chain.sh >> .../logs/nightly-chain.log 2>&1
set -uo pipefail
log(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }

log "================ nightly GPU chain START ================"

log ">>> 1/3  HHP KGML streamflow ops (run-daily-ops.sh)"
/home/zhoylman/hhp-kgml-streamflow-ops/bin/run-daily-ops.sh \
  >> /home/zhoylman/hhp-kgml-streamflow-ops/logs/cron.log 2>&1 \
  && log "    streamflow-ops OK" || log "    streamflow-ops exited nonzero (continuing)"

log ">>> 2/3  HHP KGML soil-moisture ops (run-daily-ops.sh)"
/home/zhoylman/hhp-kgml-soil-moisture-v1-ops/bin/run-daily-ops.sh \
  >> /home/zhoylman/hhp-kgml-soil-moisture-v1-ops/logs/cron.log 2>&1 \
  && log "    soil-moisture OK" || log "    soil-moisture exited nonzero (continuing)"

log ">>> 3/3  original HHP streamflow operational (current-inference.sh) [~7h, runs last]"
/home/zhoylman/streamflow-ml-operational/bash/current-inference.sh \
  > /home/zhoylman/streamflow-ml-operational/bash/log.txt 2>&1 \
  && log "    original HHP OK" || log "    original HHP exited nonzero (continuing)"

log "================ nightly GPU chain DONE ================="
