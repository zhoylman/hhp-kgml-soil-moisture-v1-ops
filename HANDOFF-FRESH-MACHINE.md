# HANDOFF — bringing up HHP KGML Soil-Moisture ops on a FRESH machine

> Audience: whoever stands this repo up on a new host (the Dell Pro Max **GB10**,
> or any fresh server). Mirrors the streamflow-ops `HANDOFF-FRESH-MACHINE.md`.
> The research-host dress rehearsal is already green for **shallow** (stitch +
> ensemble parity is bit-for-bit; see `tests/`).

---

## 0. What this repo does (one paragraph)

Daily CONUS soil-moisture inference for two depths — **shallow (0–10 cm)** and
**middle (10–50 cm)** — with a 1-D U-Net temporal CNN (`TemporalUNet`), 10 folds
per depth. Each day: refresh GridMET → build 61-band normalized forcing → run
each fold over rolling 180-day windows → keep center-60 → Gaussian-stitch to
daily → ensemble to median + IQR → compute the Beta-fit **SMI percentile**. The
temporal stitch/ensemble math is shared verbatim with the research repo via
`R/sm_smoothing_utils.R`.

**What actually ships nightly is the lead-15 _nowcast_, not the finalized
series.** A pixel only finalizes once it has +60 days of future forcing, so
"today" can never be finalized. Instead the daily run pads the window with 15
synthetic future days (persistence of day-T forcing), reads band 165 (today,
centered in the model's good bilateral regime) and scores it against the same
center-60 climatology. This removes the leading-edge wet bias (see §5). The
finalized center-60 grid path stays dormant (`SM_WINDOW_FROM` in the future)
until the ops/research grid-alignment fix lands.

---

## 1. ASK THE USER THESE BEFORE WRITING ANYTHING

1. **Host basics:** CPU core count, RAM, OS/arch (`uname -m`), disk layout + free
   space. (Drop ≈ 130 GB; daily outputs need room for per-fold intermediates —
   ~600 GB+ if retained, far less if pruned after finalize.)
2. **GPU:** `nvidia-smi` (note: on the research host NVML is currently mismatched
   and `nvidia-smi` fails, but CUDA compute still works — test with a torch
   alloc, not `nvidia-smi`). Which GPU index? Single GPU on GB10.
3. **Mounts:** where will `HHP_OPS_DATA_ROOT` (read-only drop) and
   `INFER_OUT_ROOT` (writable) live?
4. **Cron timing + GPU contention:** on the shared research host, serialize AFTER
   the streamflow job (`0 0 * * *`). On GB10 (dedicated) pick any time.
5. **Delivery:** confirm push target + the eventual S3 bucket + a **scoped IAM
   user** (SSO tokens don't work for unattended cron). Products = SMI percentile
   + raw VWC median/IQR.
6. **Depths + cadence:** both depths? trailing recompute window
   (`SM_REFRESH_DAYS`, default 120)?

---

## 2. SETUP CHECKLIST

```bash
# 0. FRESH-BOX PREREQUISITES (the DGX ships bare — none of this is preinstalled).
#    a. NVIDIA driver: confirm the kernel module matches userspace. A torch CUDA
#       alloc must succeed (NOT just `nvidia-smi` — see the NVML gotcha in §3).
#         python -c "import torch; print(torch.zeros(1,device='cuda'))"
#    b. System tools on PATH: `curl` (REQUIRED — R/2_1 downloads GridMET via curl
#       now, see §3) and `cdo` (GridMET merge). On DGX/aarch64, cdo comes from
#       conda-forge in the env below; curl is usually in the base image — verify
#       `command -v curl cdo`.
#    c. A conda/mamba for linux-aarch64 (miniforge/mambaforge). conda-forge ONLY.
#    d. Mounts/disk: read-only drop ≈130 GB; writable outputs (prune per-fold
#       intermediates after finalize — keep ensemble + SMI + recent stacks).

# 1. Clone (you do this — the repo itself never runs git).
git clone <repo> && cd hhp-kgml-soil-moisture-v1-ops

# 2. Conda env (conda-forge ONLY — resolves on linux-aarch64 / GB10/DGX; brings cdo + GDAL/terra/sf/arrow/pytorch).
conda env create -f environment.yml && conda activate hhp-kgml-sm-ops

# 3. Config — on the DGX start from the prefilled template, NOT .env.example:
cp .env.dgx .env && $EDITOR .env
#    Edit ONLY: HHP_OPS_DATA_ROOT, INFER_OUT_ROOT, CONDA_ENV_BIN/PYTHON_BIN (the
#    USER path). GB10 tuning + the lead-15 nowcast block are already set.
#    (.env.example is the generic/research-host template; .env.dgx is GB10-tuned.)
#    CRITICAL: keep the SM_LEAD_PAD=15 block — without it the run silently falls
#    back to the OLD edge-biased finalize product (see §5).

# 4. Pull the data drop from the research server (~130 GB, dominated by the
#    ensemble history baseline). Build it on research with bin/build-ops-data-drop.sh.
rsync -a --checksum research-host:/data/ssd3/hhp-kgml-soil-moisture-ops-data "$(dirname "$HHP_OPS_DATA_ROOT")/"

# 5. Verify the drop against its manifest.
python bin/verify-data-drop-manifest.py        # uses $HHP_OPS_DATA_ROOT

# 6. Sanity: the ported model loads real weights and forward-passes.
python - <<'PY'
import sys; sys.path.insert(0,"py"); import torch, model_config, define_hyperparams as HP
m=model_config.TemporalUNet(HP.num_classes,HP.input_size,HP.max_channels,HP.dropout)
m.load_state_dict(torch.load(f"{__import__('os').environ['HHP_OPS_DATA_ROOT']}/weights/shallow/fold_1/model.pt",map_location="cpu"))
print("OK", tuple(m(torch.randn(2,180,61)).shape))   # -> (2,180,1)
PY

# 7. Unit test (the shared smoothing module).
Rscript tests/test_smoothing_utils.R            # 18/18 PASS

# 8. Bootstrap GridMET. Seed from the drop (avoids re-downloading years), then
#    refresh recent + merge last 5yr. The drop carries raw annual files only.
mkdir -p "$GRIDMET_OUT_DIR"
cp -r "$HHP_OPS_DATA_ROOT/gridmet/." "$GRIDMET_OUT_DIR/"   # *_raw/<var>_<year>.nc seed
Rscript R/2_1-get-gridmet.R --years 2 --merge-years 5      # re-dl recent, merge last 5yr (fast)

# 9. Smoke-test forcing for a recent window, then one inference window/fold.
Rscript R/2_2-compute-normalized-forcing.R --from "$(date -d '-200 days' +%F)"
DEPTH_FLAG=shallow Rscript R/3_1-run-kfold-inference.R --end <recent-window-end>

# 10. First full daily run.
bash bin/run-daily-ops.sh
```

---

## 3. GOTCHAS ALREADY HANDLED (do not re-introduce)

- **Stale-output trap (THE big one).** `R/3_1`/`R/3_2` skip work when an output
  file exists (180-stack, pred-180, center-60; the `latest_complete_end` window
  gate; the ensemble `dates_done` filter). After a GridMET refresh those are
  STALE. `bin/run-daily-ops.sh` step 2 deletes every intermediate dated
  >= the refresh-from date before recomputing. Don't remove that step.
- **GPU pinning.** `CUDA_DEVICE_ORDER=PCI_BUS_ID` is exported BEFORE
  `CUDA_VISIBLE_DEVICES` (else torch picks the fastest GPU, not the nvidia-smi
  index). On multi-GPU research host, pin away from the streamflow job.
- **NVML driver/userspace mismatch BLOCKS real raster inference — reboot to fix.**
  If the loaded NVIDIA kernel module and the userspace libs are version-mismatched
  (`nvidia-smi` fails; torch warns "Can't initialize NVML"), PyTorch's CUDA
  caching allocator hard-crashes (`nvmlInit_v2_() INTERNAL ASSERT FAILED`)
  whenever it must query device memory for a LARGE allocation.
  `seq_model_pixelwise_infer` reshapes a whole tile to one contiguous tensor
  before chunking — a 512×512 tile is `[262144,180,61]` ≈ 11.5 GB — so real
  CONUS inference always triggers it. Small/synthetic tiles and streamflow's
  tiny per-basin allocations do NOT trigger it, which is misleading. **The fix
  is to reload the driver (reboot or `rmmod/modprobe nvidia`)** so the kernel
  module matches userspace — NOT an env tweak.
  Separately, `R/3_1` no longer sets `PYTORCH_CUDA_ALLOC_CONF` at all (research
  `5_2` hardcoded `expandable_segments:True`, which also forces the nvmlInit
  path); set it via env only on a known-good driver if you want it.
- **conda-forge only.** No `pytorch` channel (x86_64-only); conda-forge ships
  ARM64 CUDA builds for GB10.
- **rsync push:** `--checksum` only. NEVER `--append`/`--append-verify` (they
  skip changed-but-smaller and corrupt changed-but-larger files, exit 0).
- **Frozen band order.** The model's 61 input channels are fixed; `config/
  band-order.json` in the drop is the authority. Forcing GeoTIFFs MUST match.
- **GridMET download uses `curl`, speed-aware (so `curl` MUST be on PATH).**
  `R/2_1` no longer uses `download.file` — the GridMET server (northwestknowledge)
  is intermittently slow at night (a 64 MB file once took ~20 min), and a fixed
  timeout can't tell "slow but working" from "dead". It now shells to `curl` with
  `--speed-limit 1024 --speed-time 120` (abort only if <1 KB/s for 120 s),
  `--retry 3`, `--max-time 10800`. Plus: conditional skip (HEAD Content-Length ==
  local size → don't re-fetch a static past year), atomic `.part`+rename with a
  5 MB floor, atomic `.tmp` merge, and graceful-keep (a failed refresh keeps the
  good local file and continues rather than aborting the night). Don't revert any
  of this — the naive in-place `download.file` once corrupted every `_2025` raw
  file and wiped the merged inputs. (Same fix in streamflow-ops `2_1`.)
- **Naming.** The model is a temporal CNN, not an LSTM. This repo names it
  `TemporalUNet` everywhere; ignore the research repo's `lstm`/`BiLSTM` labels.
- **Depth facts.** shallow = 0–10 cm; middle = **10–50 cm** (fine-tune target;
  pretrained on SPoRT 10–40 cm — do NOT "correct" the label). The middle
  historical ensemble lives on **ssd4** on the research host (shallow on ssd3);
  the drop builder searches both.
- **Stitch is non-incremental in research.** `stitch_fold` rewrites a fold's
  whole daily history. We added a `--from` gate (3_2) so daily runs only rewrite
  recent days; the blend math is unchanged, so output is identical.
- **This repo never runs git.**

---

## 4. PARITY GUARANTEE

Ops reproduces research **bit-for-bit** for the deterministic stages
(stitch + ensemble): `tests/test_parity_stitch_ensemble.R` compares against the
research outputs and asserts worst |diff| == 0 (validated over 16,230 dates).
GPU inference parity (`3_1` center-60 vs research) is within float tolerance
across GPU architectures.

---

## 5. THE LEAD-15 NOWCAST (the live daily product)

The provisional/nowcast day is the leading edge of the 180-day window (band 180).
The center-60 climatology it's scored against comes from the model's *bilateral*
regime (bands 61–120). Edge vs center is a different regime of the same net, so
provisional SMI carried a systematic wet bias — catastrophic over arid pixels
with razor-thin climatology variance (Blythe AZ read **SMI ≈ +7**, "wettest-wet").

**Fix (live since 2026-06-03, both depths):** pad the window with 15 synthetic
future days and read **band 165** (today, centered in the good regime) instead of
band 180. Future days are filled by **persistence** (repeat day-T forcing) — a
hindcast showed persistence beats a climatology fill (RMSE 0.14 vs 0.29, USDM
drought-class exact 82% vs 58%) **and** needs no climatology-future store. The
nowcast is scored against the *existing* center-60 climatology, so no climatology
rebuild and ~zero added latency.

- Driven entirely by `.env`: `SM_LEAD_PAD=15`, `SM_PAD_FILL=persist`,
  `SM_TIMESCALES=1`, `SM_FORCING_CLAMP01=TRUE` (all in `.env.dgx`).
- Code: `R/lead15_build_padded_forcing.R` assembles the padded forcing dir
  (real-past symlinks + 15 persistence days, clamps to [0,1], pins the `year`
  band); `bin/run-daily-ops.sh` takes the lead-15 branch when `SM_LEAD_PAD>0`
  (runs `3_1/3_2 --leading` then `3_3 --provisional --date T --timescales 1`).
- `R/2_3-build-climatology-future-forcing.R` (the 366-day clim-future store) is
  **only** needed for `SM_PAD_FILL=clim` — skip it on the DGX (we ship `persist`).
- Validation of record: `tests/{hindcast_lead15,wetday_stress,continuity_lead15}.py`
  (USDM drought-class metric, wet-day stress, day-to-day continuity). Wet-day
  over-persistence worry was tested and NOT realized. The one caveat is rare
  sharp shallow winter surface transitions (within-1 class still 98%).

## 6. CRON + THE PARALLEL-RUN CUTOVER (do NOT decommission research host yet)

**Research host (current):** one cron entry runs `bin/nightly-chain.sh` at
`0 23 * * *` — a GPU chain that serializes three jobs on device 0 so they never
contend: streamflow-ops → soil-moisture → original-HHP. That chaining exists
because the research host has *other* GPU tenants.

**DGX (dedicated, single GPU, no other tenants):** do NOT copy `nightly-chain.sh`
— there's nothing to serialize against. Use a standalone entry:

```cron
# DGX soil-moisture nightly (pick any hour; no GPU contention here)
0 2 * * * cd /path/to/hhp-kgml-soil-moisture-v1-ops && \
  bash bin/run-daily-ops.sh >> logs/cron.log 2>&1
```

**Cutover plan — run BOTH until the DGX nightly is validated clean:**
1. Keep the research-host nightly running unchanged. It is the source of truth
   for the live dashboard during the transition.
2. Stand the DGX up to the point of a green daily run, but push to a **staging**
   target (set `SM_SKIP_PUSH=1`, or point the push at a scratch dir) so it does
   NOT overwrite the live products while unvalidated.
3. **Validation gates (all must pass on the DGX before cutover):**
   - `Rscript tests/test_smoothing_utils.R` → 18/18, and the parity test
     (Appendix A) worst |diff| == 0 on the DGX.
   - Single-window inference parity DGX vs research within float tolerance
     (per-pixel sequence model; re-run on aarch64 to confirm identical outputs).
   - **≥3 consecutive clean nightly chains** end-to-end (GridMET refresh →
     forcing → lead-15 nowcast → SMI → would-be push), no graceful-keep on stale
     forcing, products reach ~today's latency.
   - Spot-check the DGX nowcast SMI against the research-host product for the same
     date over a few pixels incl. an arid SW pixel (no +7 edge artifact).
4. Only after the gates pass: enable the real push on the DGX, then disable the
   soil-moisture step on the research host (leave streamflow/original-HHP). Keep
   the research box warm for a fallback week before reclaiming it.

## Appendix A — quick smoke commands

```bash
# Resolve all ops paths for a depth (debug):
DEPTH_FLAG=shallow Rscript -e 'source("R/sm_ops_paths.R"); str(sm_ops_paths())'
# Re-run the deterministic parity test (reads research outputs in place):
RESEARCH_SM_BASE=/data/ssd3/soil-moisture-ml-inference Rscript tests/test_parity_stitch_ensemble.R shallow
```

## Appendix B — GB10 (Dell Pro Max, Grace Blackwell, linux-aarch64)

- **Reconfig is an `.env` edit, not code** — all the tuning knobs are env vars
  (`INFER_TILE`, `INFER_SEQ_CHUNK_PX`, `SM_WORKERS`, `SM_SMI_CORES`,
  `CUDA_VISIBLE_DEVICES`). Suggested GB10 `.env`:
  `CUDA_VISIBLE_DEVICES=0`, `INFER_TILE=512`, `INFER_SEQ_CHUNK_PX=4096`,
  `SM_WORKERS=10`, `SM_SMI_CORES=10`.
- **Unified memory is the catch:** CPU + GPU share **128 GB**, so the GPU tile
  tensors, the ~13 GB forcing stack held in RAM, terra, AND the SMI `furrr`
  workers all draw from the SAME pool. Don't max `INFER_TILE`/`INFER_SEQ_CHUNK_PX`
  *and* run many big workers at once — tune against **total** (CPU+GPU) memory,
  not GPU alone. Blackwell has plenty of GPU compute, so big tiles are fine; the
  constraint is the shared RAM + the ~20 cores.
- **Cores:** only **20** (10× X925 + 10× A725) vs 128 on the research host, so
  `SM_WORKERS`/`SM_SMI_CORES` ≈ 10 (not 24), and forcing `--ncores ~10`.
- **Reference: A2000E (16 GB) here used** `INFER_TILE=256`/`INFER_SEQ_CHUNK_PX=2048`
  (~10.6 GB peak); the research host's full size is `tile 512 / seq 4096`
  (~15.5 GB) — pick per the GPU, but on GB10 also watch the shared-RAM total.
- **Single GPU:** `CUDA_VISIBLE_DEVICES=0`; the GPU-contention concern is moot.
- **cdo** (GridMET merge) and **GDAL/terra/sf/arrow/pytorch** all resolve on
  conda-forge for aarch64. Re-run the single-window inference parity on GB10 vs
  the research host to confirm identical outputs before going live.
- **Storage:** drop ≈130 GB read-only; prune per-fold intermediates after
  finalize to keep the writable area small (keep ensemble + SMI + recent stacks).
