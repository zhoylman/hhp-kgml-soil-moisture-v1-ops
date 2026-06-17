##############################################################
# sm_smoothing_utils.R
#
# SINGLE SOURCE OF TRUTH for the soil-moisture temporal-Gaussian
# stitch + k-fold ensemble math. Extracted VERBATIM (math unchanged)
# from research R/5_2-kfold-compile-sequence-and-run-uNET.R so that ops
# and research produce bit-for-bit identical daily rasters.
#
# Blends overlapping 180-day inference windows into daily VWC rasters:
#   - keep the center 60 days (bands 61:120) of each 180-day prediction,
#   - cross-fade the 30-day overlap between adjacent windows with a
#     Gaussian weight kernel,
#   - ensemble the 10 folds per day -> median + IQR.
#
# Params are authoritative here (keep_len=60, stride=30, sigma=12); nothing
# downstream should redefine them.
##############################################################

suppressPackageStartupMessages({
  library(terra)
  library(dplyr)
  library(tibble)
  library(stringr)
})

# ---------------------------------------------------------------------
# Authoritative smoothing parameters
# ---------------------------------------------------------------------
sm_smooth_params <- function() {
  keep_len    <- 60L         # keep center 60 days from each 180-day inference
  stride_days <- 30L         # step between window centers
  sigma_days  <- 12          # Gaussian width for the cross-fade (8-15 works well)
  overlap     <- keep_len - stride_days   # = 30
  stopifnot(overlap > 0, sigma_days < overlap)
  list(
    keep_len    = keep_len,
    stride_days = stride_days,
    sigma_days  = sigma_days,
    overlap     = overlap,
    timesteps   = 180L,
    center_idx  = 61:120     # center-60 bands of the 180-day window
  )
}

# Gaussian cross-fade kernel, centered at the middle of the kept 60-day block.
# Edge weight (i=1 or 60) = 0.048718; peak (i=30,31) = 0.999132.
gaussian_weights <- function(n = NULL, sigma = NULL, mid = NULL) {
  p <- sm_smooth_params()
  if (is.null(n))     n     <- p$keep_len
  if (is.null(sigma)) sigma <- p$sigma_days
  if (is.null(mid))   mid   <- (p$keep_len + 1) / 2
  i <- seq_len(n)
  exp(-0.5 * ((i - mid) / sigma)^2)
}

# Calendar dates spanned by a window's center-60 block (bands 61:120),
# given the window's end date d_end.
dates_for_center60 <- function(d_end) {
  center <- d_end - 89
  seq(center - 30, center + 29, by = "1 day")
}

# NaN-safe weighted blend of two overlapping daily layers.
# Missing (NA) contributors get zero weight; all-NA pixel -> NA.
blend_two <- function(a, b, w1, w2) {
  lapp(c(a, b), fun = function(aa, bb) {
    num <- ifelse(!is.na(aa), aa * w1, 0) + ifelse(!is.na(bb), bb * w2, 0)
    den <- ifelse(!is.na(aa), w1, 0)      + ifelse(!is.na(bb), w2, 0)
    ifelse(den > 0, num / den, NA_real_)
  })
}

# Write one daily VWC raster as vwc_<date>.tif (LZW, BIGTIFF-if-safer, tiled).
write_day <- function(r, date, out_dir) {
  out <- file.path(out_dir, paste0("vwc_", as.character(date), ".tif"))
  writeRaster(r, out, overwrite = TRUE,
              wopt = list(datatype = "FLT4S",
                          gdal = c("COMPRESS=LZW", "BIGTIFF=IF_SAFER", "TILED=YES")))
  invisible(out)
}

# Write a raster as a Cloud Optimized GeoTIFF (GDAL COG driver: internally tiled
# + overviews + cloud-friendly IFD layout). DEFLATE + floating-point predictor
# for float32; AVERAGE overviews suit continuous fields (SMI / VWC).
#
# `tags`: optional named list/vector of GeoTIFF metadata (e.g. valid_date). The
# COG driver's CreateCopy DROPS source metadata, so we translate a plain temp
# GTiff to COG and inject tags via `-mo` (which the COG driver DOES honor). Uses
# sf::gdal_utils -> the linked GDAL (no CLI dependency; portable to aarch64/GB10).
write_cog <- function(r, path, tags = NULL, overview_resampling = "AVERAGE") {
  stopifnot(requireNamespace("sf", quietly = TRUE))
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  tmp <- tempfile(fileext = ".tif")
  terra::writeRaster(r, tmp, overwrite = TRUE,
                     wopt = list(datatype = "FLT4S", gdal = c("TILED=YES", "COMPRESS=DEFLATE")))
  on.exit(unlink(tmp), add = TRUE)
  opts <- c("-of", "COG",
            "-co", "COMPRESS=DEFLATE", "-co", "PREDICTOR=3",
            "-co", paste0("OVERVIEW_RESAMPLING=", overview_resampling),
            "-co", "BIGTIFF=IF_SAFER")
  if (length(tags)) for (k in names(tags)) opts <- c(opts, "-mo", paste0(k, "=", tags[[k]]))
  sf::gdal_utils("translate", source = tmp, destination = path, options = opts)
  invisible(path)
}

# Extract the center-60 (bands 61:120) from a 180-band per-fold prediction and
# write it as a 60-band raster named by calendar date.
extract_center60 <- function(pred180_path, pred60_path, d_end) {
  p     <- sm_smooth_params()
  r180  <- rast(pred180_path)
  r60   <- r180[[p$center_idx]]
  dates <- seq(d_end - 179, d_end, by = "1 day")[p$center_idx]
  names(r60) <- paste0("vwc_", dates)
  writeRaster(r60, pred60_path, overwrite = TRUE,
              wopt = list(datatype = "FLT4S",
                          gdal = c("COMPRESS=LZW", "BIGTIFF=IF_SAFER", "TILED=YES")))
  rm(r180, r60); gc()
  invisible(pred60_path)
}

# --- Leading-edge (provisional / nowcast) helpers --------------------------
# Extract the LEADING 120 days (bands 61:180 = center-60 + trailing-60, days
# [F-119, F]) from the single window ending at F. Unlike center-60 this keeps
# the trailing days so the most recent ~60-89 days are available as a single,
# internally-consistent model estimate (no cross-window over-smoothing).
extract_leading <- function(pred180_path, out_path, F) {
  F <- as.Date(F)
  r180  <- rast(pred180_path)
  r120  <- r180[[61:180]]                       # days [F-119, F]
  dates <- seq(F - 119, F, by = "1 day")
  names(r120) <- paste0("vwc_", dates)
  writeRaster(r120, out_path, overwrite = TRUE,
              wopt = list(datatype = "FLT4S",
                          gdal = c("COMPRESS=LZW", "BIGTIFF=IF_SAFER", "TILED=YES")))
  rm(r180, r120); gc()
  invisible(out_path)
}

# Ensemble the leading single-window predictions across folds into provisional
# daily median + IQR, for days strictly AFTER `since_excl` (the finalized edge).
# leading_paths: one 120-band raster per fold (from extract_leading). No Gaussian
# stitch — each provisional day is the cross-fold median of ONE window's value.
# Returns the vector of provisional dates written.
ensemble_provisional <- function(leading_paths, F, since_excl, median_dir, iqr_dir, workers = 1L) {
  F <- as.Date(F); since_excl <- as.Date(since_excl)
  dir.create(median_dir, recursive = TRUE, showWarnings = FALSE)
  dir.create(iqr_dir,    recursive = TRUE, showWarnings = FALSE)
  days <- seq(F - 119, F, by = "1 day")         # band k -> days[k]
  ks   <- which(days > since_excl)              # provisional region only
  # (days <= since_excl are finalized -> handled by the grid stitch, skipped here)
  if (!length(ks)) return(as.Date(character(0)))

  # One day's work is fully independent of every other (band k of each fold
  # raster -> cross-fold median + IQR -> two files). The compute below is byte
  # -for-byte identical to the old sequential loop; we just fan it across days.
  # Workers are separate R processes (multisession), so re-open the rasters from
  # their paths inside the worker rather than passing terra pointers across.
  one_day <- function(k) {
    d       <- days[k]
    rasters <- lapply(leading_paths, terra::rast)
    layers  <- terra::rast(lapply(rasters, function(r) r[[k]]))
    QQ <- terra::app(layers, fun = function(v) {
      qs <- quantile(v, probs = c(0.25, 0.5, 0.75), na.rm = TRUE, names = FALSE)
      c(qs[2], qs[3] - qs[1])
    })
    terra::writeRaster(QQ[[1]], file.path(median_dir, paste0("vwc_", d, ".tif")), overwrite = TRUE,
                wopt = list(datatype = "FLT4S", gdal = c("COMPRESS=LZW","BIGTIFF=IF_SAFER","TILED=YES")))
    terra::writeRaster(QQ[[2]], file.path(iqr_dir, paste0("vwc_", d, ".tif")), overwrite = TRUE,
                wopt = list(datatype = "FLT4S", gdal = c("COMPRESS=LZW","BIGTIFF=IF_SAFER","TILED=YES")))
    d
  }

  if (workers > 1L) {
    oldplan <- future::plan(future::multisession, workers = min(workers, length(ks)))
    on.exit(future::plan(oldplan), add = TRUE)
    written <- furrr::future_map(ks, one_day, .progress = interactive())
  } else {
    written <- lapply(ks, one_day)
  }
  gc()
  do.call(c, written)                           # list of Date scalars -> Date vector (ascending)
}

# Delete date-stamped provisional rasters that have GRADUATED (embedded date
# <= finalized edge), in any of the given dirs. Matches "<stem>_<date>.tif" for
# any stem (vwc_, smi_, ...) but NEVER touches "<stem>_latest.tif". Returns count.
prune_graduated <- function(dirs, finalized_edge) {
  finalized_edge <- as.Date(finalized_edge); n <- 0L
  for (dir in dirs) {
    if (!dir.exists(dir)) next
    f <- list.files(dir, pattern = "_\\d{4}-\\d{2}-\\d{2}\\.tif$", full.names = TRUE)
    d <- as.Date(stringr::str_extract(basename(f), "\\d{4}-\\d{2}-\\d{2}"))
    drop <- f[!is.na(d) & d <= finalized_edge]
    if (length(drop)) { file.remove(drop); n <- n + length(drop) }
  }
  n
}

# Stitch one fold's center-60 chunks into a daily VWC series via the Gaussian
# cross-fade. Lead 30 days written directly, 30-day overlaps blended, tail 30
# days written directly. Mirrors research 5_2 lines ~309-385 exactly.
#
# `since` (optional Date): when set, only the chunks needed to produce days
# >= since are READ and stitched (plus a neighbour margin for the pairwise
# blend), and only days >= since are written. Output for days >= since is
# bit-identical to a full stitch, but we avoid re-reading/blending the entire
# multi-year history every run — essential for daily ops (a full stitch over
# ~530 windows x 10 folds takes hours). since = NULL reproduces research exactly.
stitch_fold <- function(fold_center_dir, fold_smoothed_dir, w = gaussian_weights(), since = NULL) {
  p        <- sm_smooth_params()
  keep_len <- p$keep_len
  overlap  <- p$overlap
  dir.create(fold_smoothed_dir, recursive = TRUE, showWarnings = FALSE)
  if (!is.null(since)) since <- as.Date(since)
  write_day <- function(r, date, out_dir) {
    if (!is.null(since) && as.Date(date) < since) return(invisible(NULL))
    # shadow the module-level write_day with the same writer + a date gate
    out <- file.path(out_dir, paste0("vwc_", as.character(date), ".tif"))
    writeRaster(r, out, overwrite = TRUE,
                wopt = list(datatype = "FLT4S",
                            gdal = c("COMPRESS=LZW", "BIGTIFF=IF_SAFER", "TILED=YES")))
    invisible(out)
  }

  center_df <- tibble(
    path = list.files(fold_center_dir,
                      pattern = "^pred-center60-\\d{4}-\\d{2}-\\d{2}\\.tif$",
                      full.names = TRUE)
  ) |>
    mutate(d_end = as.Date(str_extract(basename(path), "\\d{4}-\\d{2}-\\d{2}"))) |>
    arrange(d_end)

  # Bound processing to the recent window when `since` is set. A chunk ending at
  # d_end covers days [d_end-119, d_end-60]; the earliest chunk covering `since`
  # has d_end = since+60, so keeping d_end >= since-keep_len retains every
  # contributing chunk plus blend neighbours. The first kept chunk's lead days
  # are < since (gated out), so days >= since stitch identically to a full run.
  if (!is.null(since)) center_df <- center_df[center_df$d_end >= (since - keep_len), , drop = FALSE]

  if (nrow(center_df) == 0) return(invisible(FALSE))
  # Latest producible day = max(d_end) - keep_len (end of its center-60). If even
  # that is < since, nothing in range to write — skip (avoids a no-op stitch pass).
  if (!is.null(since) && (max(center_df$d_end) - keep_len) < since) return(invisible(FALSE))

  paths    <- center_df$path
  n_chunks <- length(paths)

  r_prev     <- rast(paths[1])
  dates_prev <- dates_for_center60(center_df$d_end[1])

  # Leading non-overlap days, written directly
  lead_n <- keep_len - overlap
  if (lead_n > 0) {
    for (i in 1:lead_n) write_day(r_prev[[i]], dates_prev[i], fold_smoothed_dir)
  }

  # Adjacent pairs: cross-fade the overlap, write interior directly
  if (n_chunks >= 2) {
    for (k in 1:(n_chunks - 1)) {
      r_cur     <- rast(paths[k + 1])
      dates_cur <- dates_for_center60(center_df$d_end[k + 1])

      prev_idx <- (keep_len - overlap + 1):keep_len
      cur_idx  <- 1:overlap
      w_prev   <- w[prev_idx]
      w_cur    <- w[cur_idx]

      for (j in seq_len(overlap)) {
        dt  <- dates_cur[j]
        out <- blend_two(r_prev[[prev_idx[j]]], r_cur[[cur_idx[j]]], w_prev[j], w_cur[j])
        write_day(out, dt, fold_smoothed_dir)
      }

      mid_start <- overlap + 1
      mid_end   <- keep_len - overlap
      if (mid_end >= mid_start) {
        for (i in mid_start:mid_end) write_day(r_cur[[i]], dates_cur[i], fold_smoothed_dir)
      }

      rm(r_prev); gc()
      r_prev     <- r_cur
      dates_prev <- dates_cur

      tf <- try(terra::tmpFiles(), silent = TRUE)
      if (!inherits(tf, "try-error") && length(tf)) suppressWarnings(file.remove(tf))
    }
  }

  # Tail of the last chunk, written directly
  if (n_chunks >= 1) {
    tail_idx <- (keep_len - overlap + 1):keep_len
    if (tail_idx[1] <= keep_len) {
      for (i in tail_idx) write_day(r_prev[[i]], dates_prev[i], fold_smoothed_dir)
    }
    rm(r_prev); gc()
  }

  invisible(TRUE)
}

# K-fold ensemble for one date: median + IQR across the fold daily rasters.
# NaN folds drop out gracefully (na.rm = TRUE).
ensemble_one_day <- function(date, paths, ensemble_median_dir, ensemble_iqr_dir) {
  out_median <- file.path(ensemble_median_dir, paste0("vwc_", date, ".tif"))
  out_iqr    <- file.path(ensemble_iqr_dir,    paste0("vwc_", date, ".tif"))
  if (file.exists(out_median) && file.exists(out_iqr)) return(invisible(TRUE))

  X  <- terra::rast(paths)
  QQ <- terra::app(X, fun = function(v) {
    qs <- quantile(v, probs = c(0.25, 0.5, 0.75), na.rm = TRUE, names = FALSE)
    c(qs[2], qs[3] - qs[1])  # median, iqr
  })
  names(QQ) <- c("median", "iqr")

  terra::writeRaster(QQ[[1]], out_median, overwrite = TRUE,
                     wopt = list(datatype = "FLT4S",
                                 gdal = c("COMPRESS=LZW", "BIGTIFF=IF_SAFER", "TILED=YES")))
  terra::writeRaster(QQ[[2]], out_iqr, overwrite = TRUE,
                     wopt = list(datatype = "FLT4S",
                                 gdal = c("COMPRESS=LZW", "BIGTIFF=IF_SAFER", "TILED=YES")))
  rm(X, QQ); gc()
  invisible(TRUE)
}
