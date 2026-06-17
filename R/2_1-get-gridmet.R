##############################################################
# 2_1-get-gridmet.R
# Title: Download, merge, and timestamp GRIDMET NetCDF data (soil-moisture ops)
#
# Fetches the last N years of annual GRIDMET NetCDFs per variable from
# northwestknowledge.net, merges them with `cdo mergetime` into a single
# per-variable NetCDF, and writes a companion time-stamp CSV. This is the
# upstream archive consumed by R/2_2-compute-normalized-forcing.R.
#
# The output layout is exactly what 2_2 expects:
#   $GRIDMET_OUT_DIR/
#     <var>_raw/<var>_<year>.nc   — annual NetCDFs (kept for re-merge)
#     gridmet_<var>.nc            — merged per-variable NetCDF
#     gridmet_<var>_time.csv      — daily timestamps (column: datetime)
#
# Modes:
#   - Bootstrap (fresh host): Rscript R/2_1-get-gridmet.R --years 4
#       Forcing needs >=730 days of history for the 730-day rolling features,
#       and a 180-day inference window stacks 180 such daily forcings, so the
#       archive must reach ~2.7 years before the newest target date. 4 years
#       gives comfortable margin.
#   - Operational refresh: Rscript R/2_1-get-gridmet.R --years 2
#       Re-downloads (overwrites) recent years; cdo re-merges every annual file
#       present in <var>_raw/, so older bootstrap years are preserved.
#
# Output dir: $GRIDMET_OUT_DIR, else $INFER_OUT_ROOT/gridmet.
# Adapted from hhp-kgml-streamflow-ops/R/2_1-get-gridmet.R (identical archive
# format and variable set).
##############################################################

suppressPackageStartupMessages({
  library(tidyverse)
  library(raster)
  library(furrr)
  library(tictoc)
})

# ---- CLI -------------------------------------------------------------------
args <- commandArgs(trailingOnly = TRUE)
years_arg <- 2L          # how many recent years to (re)download
if ("--years" %in% args) {
  i <- which(args == "--years")
  if (i + 1 > length(args)) stop("--years must be followed by an integer")
  years_arg <- as.integer(args[i + 1])
  if (is.na(years_arg) || years_arg < 1L) stop("--years must be >= 1")
}
# How many recent years to MERGE into gridmet_<var>.nc. Ops only needs enough
# history for the 730-day rolling features + a 180-day window + buffer (~3yr);
# 5 is a safe default. This is decoupled from how many annual files happen to
# sit in <var>_raw/ — crucial when running against a host whose _raw/ holds the
# full multi-decade research archive (merging all of it is far too slow). 0 =
# merge everything (legacy behaviour).
merge_years_arg <- 5L
if ("--merge-years" %in% args) {
  i <- which(args == "--merge-years")
  if (i + 1 > length(args)) stop("--merge-years must be followed by an integer")
  merge_years_arg <- as.integer(args[i + 1])
  if (is.na(merge_years_arg) || merge_years_arg < 0L) stop("--merge-years must be >= 0")
}

# ---- Output path -----------------------------------------------------------
GRIDMET_OUT_DIR <- Sys.getenv("GRIDMET_OUT_DIR")
if (GRIDMET_OUT_DIR == "") {
  infer_out <- Sys.getenv("INFER_OUT_ROOT")
  if (infer_out == "") {
    stop("Neither GRIDMET_OUT_DIR nor INFER_OUT_ROOT env vars are set — see .env.example")
  }
  GRIDMET_OUT_DIR <- file.path(infer_out, "gridmet")
}
dir.create(GRIDMET_OUT_DIR, recursive = TRUE, showWarnings = FALSE)

current_year <- as.integer(format(Sys.Date(), "%Y"))
years_to_fetch <- seq(current_year - years_arg + 1L, current_year)

message(sprintf("[gridmet] Output dir : %s", GRIDMET_OUT_DIR))
message(sprintf("[gridmet] Years      : %s", paste(years_to_fetch, collapse = ", ")))

# ---- GRIDMET variables (must match R/2_2 forcing build) --------------------
gridmet_vars <- c("bi", "fm100", "fm1000", "pet", "pr", "srad", "tmmn", "tmmx", "vpd")

# ---- Per-variable fetch + merge --------------------------------------------
download_and_merge <- function(variable, years, out_root) {
  raw_dir   <- file.path(out_root, paste0(variable, "_raw"))
  merged_nc <- file.path(out_root, paste0("gridmet_", variable, ".nc"))
  time_csv  <- file.path(out_root, paste0("gridmet_", variable, "_time.csv"))
  dir.create(raw_dir, recursive = TRUE, showWarnings = FALSE)

  # Robust fetch: the GridMET server is intermittently slow at night and the
  # files are 50-90 MB, so the default 60s timeout + no retry caused transient
  # failures that aborted the whole nightly run. Use a long timeout, retry with
  # backoff, write to a temp file then rename (so a failed download never clobbers
  # a good existing copy), and if a refresh ultimately fails but we already have a
  # usable file, KEEP it and continue (run proceeds on slightly-stale forcing;
  # next success catches up) rather than killing the run.
  old_to <- getOption("timeout"); options(timeout = 3000)
  on.exit(options(timeout = old_to), add = TRUE)
  for (yr in years) {
    url  <- sprintf("https://www.northwestknowledge.net/metdata/data/%s_%d.nc", variable, yr)
    dest <- file.path(raw_dir, sprintf("%s_%d.nc", variable, yr))
    # CONTINGENCY (2026-06-13): only re-download if the server copy DIFFERS from
    # ours (HTTP Content-Length vs local size). Complete past years match -> skip:
    # re-fetching static years nightly is what hammered the slow server and let the
    # old bug clobber good data. The growing current year mismatches -> re-fetch; a
    # corrupt/missing local file also mismatches -> auto-repair. HEAD failure (server
    # down) leaves remote_len NA -> falls through to the robust download below.
    remote_len <- tryCatch({
      cl <- grep("content-length", curlGetHeaders(url, timeout = 30), ignore.case = TRUE, value = TRUE)
      if (length(cl)) as.numeric(gsub("[^0-9]", "", tail(cl, 1))) else NA_real_
    }, error = function(e) NA_real_)
    local_sz <- if (file.exists(dest)) file.info(dest)$size else NA_real_
    if (!is.na(remote_len) && !is.na(local_sz) && local_sz > 5e6 && local_sz == remote_len) {
      message(sprintf("[gridmet] %s_%d: unchanged on server (%.0f MB) — skip", variable, yr, local_sz/1e6))
      next
    }
    tmp  <- paste0(dest, ".part")
    ok <- FALSE
    for (attempt in 1:4) {
      # SPEED-AWARE download (curl): time out on STALL, not total duration. A fixed
      # download.file(timeout=) can't tell "slow but working" from "dead" — it killed
      # the big srad mid-transfer on a throttled server. --speed-limit/--speed-time
      # abort only if <1KB/s for 120s (effectively dead); a slow-but-steady transfer
      # runs to completion regardless of file size, so no per-season timeout tuning.
      res <- tryCatch({
        st <- system2("curl", c("-sS", "--connect-timeout", "30",
                                "--speed-limit", "1024", "--speed-time", "120",
                                "--retry", "3", "--retry-delay", "15", "--max-time", "10800",
                                "-o", tmp, url))
        st == 0L && file.exists(tmp) && file.info(tmp)$size > 5e6
      }, error = function(e) { message(sprintf("[gridmet] %s_%d try %d/4: %s", variable, yr, attempt, conditionMessage(e))); FALSE })
      if (isTRUE(res)) { file.rename(tmp, dest); ok <- TRUE; break }
      unlink(tmp); if (attempt < 4) Sys.sleep(10 * attempt)
    }
    if (!ok) {
      if (file.exists(dest) && file.info(dest)$size > 5e6) {
        message(sprintf("[gridmet] %s_%d: refresh failed after 4 tries — KEEPING existing file (stale-OK, continue)", variable, yr))
      } else {
        stop(sprintf("[gridmet] %s_%d: download failed after 4 tries and no usable existing file", variable, yr))
      }
    }
  }

  all_annual <- sort(list.files(raw_dir, pattern = "\\.nc$", full.names = TRUE))
  if (length(all_annual) == 0L) stop(sprintf("[gridmet] No annual NetCDFs found in %s", raw_dir))

  # Merge only the most recent N years (ops needs ~3yr; default 5). Decoupled
  # from how many files sit in _raw/ so a huge multi-decade archive doesn't make
  # cdo mergetime crawl. merge_years_arg == 0 -> merge everything (legacy).
  if (merge_years_arg > 0L && length(all_annual) > merge_years_arg) {
    all_annual <- utils::tail(all_annual, merge_years_arg)
  }

  # Atomic merge: build into a temp then rename, so a FAILED merge never destroys
  # the existing good merged file (the prior remove-then-merge wiped gridmet_*.nc).
  merged_tmp <- paste0(merged_nc, ".tmp")
  if (file.exists(merged_tmp)) file.remove(merged_tmp)
  cmd <- paste("cdo mergetime", paste(shQuote(all_annual), collapse = " "), shQuote(merged_tmp))
  status <- system(cmd)
  if (status != 0L) { unlink(merged_tmp); stop(sprintf("[gridmet] cdo mergetime failed for %s (exit %d) — kept existing merged file", variable, status)) }
  file.rename(merged_tmp, merged_nc)

  data <- raster::brick(merged_nc)
  time <- tibble::tibble(
    datetime = as.Date(as.numeric(substring(names(data), 2)), origin = "1900-01-01")
  )
  readr::write_csv(time, time_csv)
  message(sprintf("[gridmet] %s: %d annual files merged -> %s (%d days)",
                  variable, length(all_annual), basename(merged_nc), nrow(time)))
  invisible(merged_nc)
}

# ---- Parallel fan-out ------------------------------------------------------
future::plan(future::multisession, workers = min(9L, length(gridmet_vars)))

tictoc::tic("GRIDMET fetch + merge")
results <- furrr::future_map(gridmet_vars, function(v) {
  tictoc::tic(sprintf("  %s", v))
  out <- download_and_merge(v, years_to_fetch, GRIDMET_OUT_DIR)
  tictoc::toc()
  out
})
tictoc::toc()

future::plan(future::sequential)
message("[gridmet] Done.")
