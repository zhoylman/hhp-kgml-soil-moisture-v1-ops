# HHP KGML Soil Moisture — Operational Pipeline

Daily CONUS soil-moisture inference for **both depth layers** — shallow
(0–10 cm) and middle (10–50 cm) — using the KGML temporal 1-D U-Net CNN
ensemble (10 folds per depth). Deployed as a self-contained operational repo.
Companion to the research repo at `hhp-kgml-soil-moisture-v1`; consumes a
read-only data drop built by `bin/build-ops-data-drop.sh`.

> **Note on naming.** The research repo labels this model `lstm`/`BiLSTM`. It is
> **not** an LSTM — it is a 1-D U-Net-style temporal CNN (`nn.Conv1d`,
> `[B,180,61] → [B,180,1]`, Softplus output). This repo names everything for
> what it actually is.

## Products

Per depth, per day:
- **Raw VWC** — 10-fold ensemble **median** and **IQR** GeoTIFFs (`vwc_YYYY-MM-DD.tif`).
- **SMI percentile** — Beta-fit Soil Moisture Index percentile/anomaly against a
  30-year climatology (the operational web product).

Each product comes in two flavors, in **separate folders**, and a given date is
in exactly one:
- **Final (non-provisional):** stride-30, Gaussian-blended center-60 ensemble.
  The stable, verbatim-with-research product. Lags ~60–90 days behind today
  (`ensemble-smoothed-daily-<depth>/`, `products-<depth>/smi/`).
- **Provisional (nowcast):** the most recent ~60–89 days, from a **single**
  window ending at the latest forcing (~2 days behind real-time), recomputed each
  run. Internally consistent (one model run, not over-smoothed across windows);
  values revise daily and **graduate** into the final folders once a 30-day grid
  window covers them (`ensemble-provisional-<depth>/`, `products-<depth>/smi-provisional/`).

**Delivery format.** All `products-<depth>/` outputs (SMI + VWC median/IQR, final
and provisional) are **Cloud Optimized GeoTIFFs** (tiled + overviews). Each is
written both as a **date-stamped archive** (`smi_YYYY-MM-DD.tif`) and as a stable
**`*_latest.tif`** whose valid date is embedded in the GeoTIFF metadata
(`valid_date`, `day_of_year`, `depth`, `product`, `status`, `clim_years`). The SMI
grid is the Beta-fit standardized anomaly over the matching day-of-year across the
last 30 years **including the current year** (e.g. 1997–2026).

Native CONUS grid: EPSG:4326, 1386×585, 0.041667° (~4.6 km), float32 LZW GeoTIFF.

## Script layout

```
R/2_1-get-gridmet.R                  ┐  Phase 2 — Daily refresh (cron-triggered)
R/2_2-compute-normalized-forcing.R   ┘    one 61-band normalized forcing tif/day (= research 5_1)

py/raster_inference.py               ┐  Phase 3 — Inference + finalize (cron-triggered)
R/3_1-run-kfold-inference.R          │    build 180-day stacks → raster_inference per fold → center-60
R/3_2-stitch-and-ensemble.R          │    Gaussian stitch per fold → median/IQR ensemble
R/3_3-finalize.R                     ┘    SMI percentile + raw VWC delivery products

R/sm_smoothing_utils.R               (SINGLE SOURCE OF TRUTH for the temporal-Gaussian
                                      stitch + ensemble math; sourced by 3_1/3_2)
py/model_config.py                   (TemporalUNet arch — loads ported state_dict)
py/define_hyperparams.py             (hyperparameters)
```

The temporal-Gaussian smoothing parameters (`keep_len=60, stride=30,
sigma=12`, 180-day windows) live in `R/sm_smoothing_utils.R` and are the
verbatim-reuse target shared with the research pipeline.

## Quickstart on a fresh ops server

```
git clone <this repo>          # (clone done by you — this repo never runs git)
cd hhp-kgml-soil-moisture-v1-ops
conda env create -f environment.yml && conda activate hhp-kgml-sm-ops

cp .env.example .env
$EDITOR .env

# Pull the data drop from the research server (run this on the ops server).
# ~130 GB (dominated by the historical VWC ensemble baseline for percentiles).
rsync -a --checksum research-server:/data/ssd3/hhp-kgml-soil-moisture-ops-data /your/local/path/

# Verify the drop's integrity against its manifest.
HHP_OPS_DATA_ROOT=/your/local/path/hhp-kgml-soil-moisture-ops-data \
  python bin/verify-data-drop-manifest.py

# Bootstrap: download ≥730 days of GridMET (rolling features need 730d history).
Rscript R/2_1-get-gridmet.R --years 3
```

## Daily cron run

`bin/run-daily-ops.sh` is the self-contained cron entry point. It refreshes
GridMET, **clears the stale resume-skip intermediates for the refreshed
period** (the critical stale-output trap), builds forcing, runs inference +
stitch + ensemble + finalize for **both depths**, and pushes products. It is
serialized **after** the streamflow job to avoid GPU contention.

## Env vars

| Var | What it means |
|---|---|
| `HHP_OPS_DATA_ROOT` | Read-only data drop (weights, scalers, static, band-order, historical baseline). Required. |
| `INFER_OUT_ROOT` | Writable root for daily outputs. Required. |
| `DEPTH_FLAG` | `shallow` (0–10cm) or `middle` (10–50cm). `run-daily-ops.sh` loops both. |
| `FORCING_NORM_DIR` | Daily normalized forcing tifs. Defaults to `$INFER_OUT_ROOT/historical-forcing-data-normalized`. |
| `GRIDMET_OUT_DIR` | GridMET NetCDFs. Defaults to `$INFER_OUT_ROOT/gridmet`. |
| `CUDA_DEVICE_ORDER` | Must be `PCI_BUS_ID`, set **before** `CUDA_VISIBLE_DEVICES`. |
| `CUDA_VISIBLE_DEVICES` | GPU index (pin away from the concurrent streamflow job). |

## The data drop

Built on the research server by `bin/build-ops-data-drop.sh` into
`/data/ssd3/hhp-kgml-soil-moisture-ops-data`. It is the **authoritative,
portable host** for everything ops needs and for the historical VWC ensemble
baseline that the SMI percentile climatology reads. Per depth it holds:
`weights/{shallow,middle}/fold_{1..10}/model.pt`, `config/` (pretrain min-max
scalers, frozen 61-band order, smoothing params), `static/` (31 aligned 4 km
rasters + aligned stack), `examples/` (a sample normalized forcing tif),
`inference-history/{shallow,middle}/` (the ensemble median/IQR daily series,
source `ensemble-smoothed-daily-{depth}`), and `gridmet/<var>_raw/` (a ~5-year
seed of raw annual GridMET so a fresh box bootstraps without re-downloading
history — NOT the 300 GB merged archive).
Old drop preserved at `<drop>.previous` for one-step rollback; integrity via
`manifest.json` + `bin/verify-data-drop-manifest.py`.

## Target hardware: Dell Pro Max GB10

`linux-aarch64` (Grace Blackwell, 128 GB unified CPU+GPU memory, single GPU).
`environment.yml` is **conda-forge-only** so it resolves on ARM64. Tune
`raster_inference.py` `--batch_size`/`--tile`/`--seq_chunk_px` empirically
against the unified memory budget. See `HANDOFF-FRESH-MACHINE.md`.

## What this repo is NOT

- Not a training environment — training/fine-tuning lives in the research repo.
- Not the full GridMET historical archive — only the trailing operational
  window (≥730 days) is fetched.
- Does not run git — file management only.

## Parity guarantee

The ops repo produces outputs identical (within float tolerance) to the
research pipeline for the same date. Acceptance test: `tests/test_parity.py`.
