##############################################################
# 3_1-run-kfold-inference.R
#
# Phase 3a: per-window k-fold inference for one depth.
#   - Assemble the shared 180-day forcing stack for each window (ending d_end).
#   - Run each fold's TemporalUNet on that stack via py/raster_inference.py.
#   - Trim each 180-band prediction to its center-60 (bands 61:120).
#
# Ported from research R/5_2 (inference section). All hardcoded /data/ssd*
# paths are replaced by env vars (see R/sm_ops_paths.R). The temporal-window
# constants and the center-60 trim come from the shared, unit-tested module
# R/sm_smoothing_utils.R — the single source of truth.
#
# Stitching + ensemble live in R/3_2-stitch-and-ensemble.R.
#
# Usage:
#   DEPTH_FLAG=shallow Rscript R/3_1-run-kfold-inference.R              # all scheduled windows (auto-resume)
#   Rscript R/3_1-run-kfold-inference.R --depth middle
#   Rscript R/3_1-run-kfold-inference.R --end 2020-06-30               # a single window (e.g. for parity tests)
#   Rscript R/3_1-run-kfold-inference.R --end 2020-05-31,2020-06-30    # several specific windows
#
# NOTE: this script's resume-skip logic (file.exists on the 180-stack, pred-180,
# center-60, and the latest_complete_end window gate) can silently reuse stale
# outputs after a GridMET refresh. bin/run-daily-ops.sh clears those
# intermediates for the refreshed range BEFORE calling this script.
##############################################################

suppressPackageStartupMessages({
  library(terra)
  library(tidyverse)
  library(glue)
  library(stringr)
  library(lubridate)
  library(tictoc)
})

# ---- repo + shared modules -------------------------------------------------
resolve_repo <- function() {
  env <- Sys.getenv("OPS_REPO")
  if (env != "") return(normalizePath(env))
  ca <- commandArgs(trailingOnly = FALSE)
  f  <- sub("^--file=", "", grep("^--file=", ca, value = TRUE))
  if (length(f)) return(normalizePath(file.path(dirname(f), "..")))
  normalizePath("..")
}
REPO <- resolve_repo()
source(file.path(REPO, "R", "sm_ops_paths.R"))
source(file.path(REPO, "R", "sm_smoothing_utils.R"))

terraOptions(memfrac = 0.7)

# ---- CLI -------------------------------------------------------------------
args <- commandArgs(trailingOnly = TRUE)
get_opt <- function(flag) {
  if (flag %in% args) {
    i <- which(args == flag)
    if (i + 1 > length(args)) stop(flag, " must be followed by a value")
    return(args[i + 1])
  }
  NULL
}
depth_opt <- get_opt("--depth")
if (!is.null(depth_opt)) Sys.setenv(DEPTH_FLAG = depth_opt)
end_opt <- get_opt("--end")  # comma-separated YYYY-MM-DD, optional
leading <- ("--leading" %in% args)  # provisional: one window at the latest forcing date
# Recent-window floor: only schedule windows with d_end >= this. Essential for an
# isolated/fresh INFER_OUT_ROOT (no pred-180 history) so auto-resume doesn't
# schedule 40 years. From --window-from or $SM_WINDOW_FROM.
window_from <- get_opt("--window-from")
if (is.null(window_from) && Sys.getenv("SM_WINDOW_FROM") != "") window_from <- Sys.getenv("SM_WINDOW_FROM")

P <- sm_ops_paths()
depth_flag <- P$depth_flag
message("Depth: ", depth_flag, " | repo: ", REPO)

# ---- inference configuration (matches research 5_2) ------------------------
python_bin   <- Sys.getenv("PYTHON_BIN", unset = Sys.which("python"))
if (python_bin == "") stop("No python found; set PYTHON_BIN or activate the conda env")
infer_script <- file.path(REPO, "py", "raster_inference.py")
model_py_dir <- file.path(REPO, "py")
model_class  <- "TemporalUNet"

getenv_int <- function(name, default) {
  v <- Sys.getenv(name, "")
  if (v == "") return(default)
  as.integer(v)
}

p <- sm_smooth_params()
timesteps         <- p$timesteps         # 180
channels_per_step <- 61L
# Tile/chunk/batch are MEMORY knobs only — this is a per-pixel sequence model
# (no spatial receptive field, overlap=0), so changing them does NOT change
# output values. Defaults suit a large GPU (48GB RTX 6000 Ada). For the 16GB
# RTX 2000E Ada (the nightly target on this host, shared with streamflow), set
# INFER_TILE=128 (or 256) so the per-tile reshape [tile^2,180,61] fits VRAM.
tile_px           <- getenv_int("INFER_TILE", 512L)        # 16GB card: 128-256
overlap_px        <- getenv_int("INFER_OVERLAP", 0L)       # must stay 0 (per-pixel model)
batch_size        <- getenv_int("INFER_BATCH_SIZE", 1L)
seq_chunk_px      <- getenv_int("INFER_SEQ_CHUNK_PX", 4096L)
device            <- Sys.getenv("INFER_DEVICE", "cuda")
read_workers      <- getenv_int("INFER_READ_WORKERS", 16L)
prefetch_batches  <- getenv_int("INFER_PREFETCH_BATCHES", 2L)
pin_memory_flag   <- TRUE

cuda_order   <- Sys.getenv("CUDA_DEVICE_ORDER",   "PCI_BUS_ID")
cuda_visible <- Sys.getenv("CUDA_VISIBLE_DEVICES", "0")

# ---- discover fold models from the data drop -------------------------------
# Drop layout: weights/<depth>/fold_<N>/model.pt
find_fold_models <- function(root) {
  dirs <- list.dirs(root, recursive = FALSE, full.names = TRUE)
  if (length(dirs) == 0) return(character(0))
  candidates <- file.path(dirs, "model.pt")
  keep <- file.exists(candidates)
  if (!any(keep)) return(character(0))
  folds    <- basename(dirs[keep])
  fold_ids <- sub("^(fold_\\d+).*", "\\1", folds)
  setNames(candidates[keep], fold_ids)
}
fold_models <- find_fold_models(P$models_root)
if (length(fold_models) == 0) stop("No fold model.pt files found in: ", P$models_root)
message("Discovered fold models: ", paste(names(fold_models), collapse = ", "))

# ---- output dirs -----------------------------------------------------------
invisible(lapply(c(P$stack_dir, P$pred_dir, P$center_dir, P$time_dir),
                 dir.create, recursive = TRUE, showWarnings = FALSE))
pred_dir_f   <- setNames(file.path(P$pred_dir,   names(fold_models)), names(fold_models))
center_dir_f <- setNames(file.path(P$center_dir, names(fold_models)), names(fold_models))
invisible(lapply(c(pred_dir_f, center_dir_f), dir.create, recursive = TRUE, showWarnings = FALSE))

# ---- helpers ---------------------------------------------------------------
build_180_stack <- function(d_end, dir_daily = P$forcing_dir) {
  dates <- seq(d_end - 179, d_end, by = "1 day")
  paths <- file.path(dir_daily, paste0("normalized-data-", as.character(dates), ".tif"))
  if (!all(file.exists(paths))) return(NULL)
  rs  <- lapply(paths, rast)
  stk <- rast(rs)
  names(stk) <- paste0("day", sprintf("%03d_", seq_along(dates)), names(stk))
  stk
}

write_time_csv <- function(d_end, which = c("full180", "center60")) {
  which <- match.arg(which)
  full_dates <- seq(d_end - 179, d_end, by = "1 day")
  if (which == "full180") {
    tibble(band = seq_along(full_dates), date = full_dates) |>
      write_csv(file.path(P$time_dir, glue("time-180-{as.character(d_end)}.csv")))
  } else {
    keep_idx <- p$center_idx
    tibble(band = seq_along(keep_idx), date = full_dates[keep_idx]) |>
      write_csv(file.path(P$time_dir, glue("time-center60-{as.character(d_end)}.csv")))
  }
}

run_inference <- function(inp_tif, out_tif, model_path) {
  env <- c(
    paste0("CUDA_DEVICE_ORDER=", cuda_order),
    paste0("CUDA_VISIBLE_DEVICES=", cuda_visible),
    "GDAL_NUM_THREADS=16", "GDAL_CACHEMAX=8192",
    "OMP_NUM_THREADS=16", "OPENBLAS_NUM_THREADS=16", "MKL_NUM_THREADS=16",
    "NUMEXPR_MAX_THREADS=16", "OMP_WAIT_POLICY=PASSIVE", "MALLOC_ARENA_MAX=4"
  )
  # IMPORTANT: do NOT set PYTORCH_CUDA_ALLOC_CONF unless the user explicitly
  # provides it. Setting it at all (even max_split_size_mb) makes the CUDA
  # caching allocator take an nvmlInit path that HARD-CRASHES on hosts with a
  # driver/userspace version mismatch (research 5_2 hardcoded expandable_segments
  # here). Streamflow sets nothing and runs fine. Override only on a known-good
  # driver, e.g. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
  alloc_conf <- Sys.getenv("PYTORCH_CUDA_ALLOC_CONF", "")
  if (nzchar(alloc_conf)) env <- c(env, paste0("PYTORCH_CUDA_ALLOC_CONF=", alloc_conf))
  logf <- sub("\\.tif$", ".log", out_tif)
  args <- c(
    infer_script, "--model", model_path,
    "--inp", inp_tif, "--out", out_tif,
    "--timesteps", as.character(timesteps),
    "--channels_per_step", as.character(channels_per_step),
    "--model_layout", "TC", "--write_mode", "multiband", "--model_kind", "seq",
    "--use_state_dict", "--model_py_dir", model_py_dir, "--model_class", model_class,
    "--seq_chunk_px", as.character(seq_chunk_px),
    "--tile", as.character(tile_px), "--overlap", as.character(overlap_px),
    "--batch_size", as.character(batch_size), "--device", device,
    "--read_workers", as.character(read_workers),
    "--prefetch_batches", as.character(prefetch_batches)
  )
  if (isTRUE(pin_memory_flag)) args <- c(args, "--pin_memory")
  system2(command = python_bin, args = args, env = env, stdout = logf, stderr = logf)
}

# ---- leading (provisional) mode: ONE window at the latest forcing date -----
if (leading) {
  fdates <- sort(as.Date(stringr::str_extract(
    basename(list.files(P$forcing_dir, pattern = "^normalized-data-.*\\.tif$")),
    "\\d{4}-\\d{2}-\\d{2}")))
  if (!length(fdates)) stop("No forcing files in ", P$forcing_dir)
  F <- max(fdates)
  message("Leading (provisional) window: d_end = ", F, " (latest forcing)")

  # fresh each run: keep only the latest leading window
  unlink(P$leading_pred_dir, recursive = TRUE)
  unlink(P$leading_center_dir, recursive = TRUE)
  lead_pred_f   <- setNames(file.path(P$leading_pred_dir,   names(fold_models)), names(fold_models))
  lead_center_f <- setNames(file.path(P$leading_center_dir, names(fold_models)), names(fold_models))
  invisible(lapply(c(P$stack_dir, lead_pred_f, lead_center_f),
                   dir.create, recursive = TRUE, showWarnings = FALSE))

  stack_path <- file.path(P$stack_dir, glue("leading-{as.character(F)}.tif"))
  stk <- build_180_stack(F)
  if (is.null(stk)) stop("Missing forcing for the 180-day leading window ending ", F)
  writeRaster(stk, stack_path, overwrite = TRUE,
              wopt = list(datatype = "FLT4S", gdal = c("COMPRESS=LZW","BIGTIFF=IF_SAFER","TILED=YES")))
  rm(stk); gc()

  for (fold_id in names(fold_models)) {
    pred180 <- file.path(lead_pred_f[[fold_id]],   glue("pred-180-{as.character(F)}.tif"))
    lead120 <- file.path(lead_center_f[[fold_id]], glue("pred-leading-{as.character(F)}.tif"))
    message("  [", fold_id, "] leading inference ...")
    status <- run_inference(stack_path, pred180, fold_models[[fold_id]])
    if (!identical(status, 0L)) { message("  [", fold_id, "] FAILED (status=", status, ")"); next }
    extract_leading(pred180, lead120, F)   # bands 61:180 -> days [F-119, F]
  }
  if (file.exists(stack_path)) file.remove(stack_path)
  tf <- try(terra::tmpFiles(), silent = TRUE)
  if (!inherits(tf, "try-error") && length(tf)) suppressWarnings(file.remove(tf))
  message("Leading inference done -> ", P$leading_center_dir)
  quit(save = "no", status = 0)
}

# ---- build window schedule -------------------------------------------------
daily_df <- tibble(
  path = list.files(P$forcing_dir, pattern = "^normalized-data-.*\\.tif$", full.names = TRUE)
) |>
  mutate(date = as.Date(str_extract(basename(path), "(?<=normalized-data-).*(?=\\.tif)"))) |>
  arrange(date)

if (nrow(daily_df) <= 200) stop("Not enough daily forcing files to cover 180-day windows.")
all_dates <- daily_df$date

if (!is.null(end_opt)) {
  ends <- as.Date(strsplit(end_opt, ",")[[1]])
  message("Explicit window end(s): ", paste(ends, collapse = ", "))
} else {
  centers <- all_dates[seq(90, length(all_dates) - 90, by = p$stride_days)]
  ends    <- centers + 89

  # auto-resume: skip windows already complete across ALL folds
  latest_complete_end <- function(pred_dir_f) {
    last_by_fold <- vapply(
      names(pred_dir_f),
      function(fid) {
        f <- list.files(pred_dir_f[[fid]],
                        pattern = "^pred-180-\\d{4}-\\d{2}-\\d{2}\\.tif$", full.names = FALSE)
        if (!length(f)) return(as.Date(NA))
        max(as.Date(stringr::str_extract(f, "\\d{4}-\\d{2}-\\d{2}")))
      }, FUN.VALUE = as.Date(NA)
    )
    if (all(is.na(last_by_fold))) return(as.Date(NA))
    min(last_by_fold, na.rm = TRUE)
  }
  res_done <- latest_complete_end(pred_dir_f)
  if (!is.na(res_done)) {
    ends <- ends[ends > res_done]
    message("Auto-resume: all folds complete through ", res_done,
            " | remaining windows: ", length(ends))
  } else {
    message("Auto-resume: no completed windows detected; starting from the beginning.")
  }
}
if (!is.null(window_from)) {
  ends <- ends[ends >= as.Date(window_from)]
  message("Window floor (--window-from ", window_from, "): ", length(ends), " windows remain")
}
message("Total windows to process (stride=", p$stride_days, "): ", length(ends))

# ---- main loop: build stack once, run all folds ----------------------------
tictoc::tic(glue("Running {depth_flag} inference"))
for (d_end in ends) {
  d_end <- as.Date(d_end)
  message("\n=== Window ending ", d_end, " ===")

  stack_path <- file.path(P$stack_dir, glue("inference-{as.character(d_end)}.tif"))
  if (!file.exists(stack_path)) {
    stk <- build_180_stack(d_end)
    if (is.null(stk)) { message("  Skipping ", d_end, " (missing daily inputs)."); next }
    writeRaster(stk, stack_path, overwrite = TRUE,
                wopt = list(datatype = "FLT4S",
                            gdal = c("COMPRESS=LZW", "BIGTIFF=IF_SAFER", "TILED=YES")))
    rm(stk); gc()
  } else {
    message("  Forcing stack already exists.")
  }

  write_time_csv(d_end, "full180")
  write_time_csv(d_end, "center60")

  for (fold_id in names(fold_models)) {
    model_path   <- fold_models[[fold_id]]
    pred180_path <- file.path(pred_dir_f[[fold_id]],   glue("pred-180-{as.character(d_end)}.tif"))
    pred60_path  <- file.path(center_dir_f[[fold_id]], glue("pred-center60-{as.character(d_end)}.tif"))

    if (!file.exists(pred180_path)) {
      message("  [", fold_id, "] inference ...")
      status <- run_inference(stack_path, pred180_path, model_path)
      if (!identical(status, 0L)) {
        message("  [", fold_id, "] FAILED for ", d_end, " (status=", status, ")."); next
      }
    } else {
      message("  [", fold_id, "] 180-band prediction already exists.")
    }

    if (!file.exists(pred60_path)) {
      extract_center60(pred180_path, pred60_path, d_end)   # shared module: bands 61:120
    } else {
      message("  [", fold_id, "] center-60 already exists.")
    }
  }

  if (file.exists(stack_path)) file.remove(stack_path)
  tf <- try(terra::tmpFiles(), silent = TRUE)
  if (!inherits(tf, "try-error") && length(tf)) suppressWarnings(file.remove(tf))
  gc()
}
tictoc::toc()
message("\nInference done. Center-60 per-fold outputs in: ", P$center_dir)
