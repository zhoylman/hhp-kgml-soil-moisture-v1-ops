##############################################################
# 3_3-finalize.R
#
# Phase 3c: build the delivery products for one depth and target date(s):
#   1. SMI percentile / standardized anomaly — per-pixel Beta fit of the VWC
#      climatology for the target month-day, returning the standardized anomaly
#      (qnorm of the fitted CDF at the target year). Ported VERBATIM from
#      research R/X_X-compute-anomaly-for-day-of-interest.R (beta_fit_smi).
#   2. Raw VWC ensemble median + IQR — already written by R/3_2; this stage just
#      confirms they exist and reports the delivery set.
#
# The climatology series is read from BOTH the fresh ensemble median output
# ($INFER_OUT_ROOT/ensemble-smoothed-daily-<depth>/median) and the read-only
# historical baseline in the data drop (inference-history/<depth>/median), so
# only the ensemble (not the big per-fold intermediates) is needed on the ops
# machine.
#
# Usage:
#   DEPTH_FLAG=shallow Rscript R/3_3-finalize.R                 # latest ensemble date
#   Rscript R/3_3-finalize.R --depth middle --date 2025-09-03 --cores 16
#   Rscript R/3_3-finalize.R --date 2025-09-01,2025-09-02,2025-09-03
##############################################################

suppressPackageStartupMessages({
  library(terra)
  library(lubridate)
  library(glue)
  library(dplyr)
  library(stringr)
})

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
source(file.path(REPO, "R", "sm_smoothing_utils.R"))   # write_cog, prune_graduated

# ---- CLI -------------------------------------------------------------------
args <- commandArgs(trailingOnly = TRUE)
get_opt <- function(flag, default = NULL) {
  if (flag %in% args) { i <- which(args == flag); if (i + 1 > length(args)) stop(flag, " needs a value"); return(args[i + 1]) }
  default
}
depth_opt <- get_opt("--depth"); if (!is.null(depth_opt)) Sys.setenv(DEPTH_FLAG = depth_opt)
date_opt  <- get_opt("--date")
clim_years <- as.integer(get_opt("--clim-years", "30"))
# Cores for the per-pixel Beta fit. CAP well under R's ~128-connection limit
# (detectCores()-1 = 127 on a 128-core box overflows makeCluster) and leave room
# for co-running jobs. Override with --cores / $SM_SMI_CORES.
cores      <- as.integer(get_opt("--cores", Sys.getenv("SM_SMI_CORES", "")))
if (is.na(cores) || cores < 1L) cores <- min(max(1L, parallel::detectCores() - 1L), 24L)
min_years_required <- as.integer(get_opt("--min-years", "20"))
provisional <- ("--provisional" %in% args)  # SMI for the leading/provisional days

P <- sm_ops_paths()
message("Depth: ", P$depth_flag, " | clim_years: ", clim_years, " | cores: ", cores,
        if (provisional) " | PROVISIONAL" else "")

# ---- beta_fit_smi (verbatim from research anomaly script) ------------------
beta_fit_smi <- function(x, climatology_length = 30L, return_latest = TRUE) {
  x <- as.numeric(x); x <- x[is.finite(x)]
  if (!length(x)) return(NA_real_)
  x <- utils::tail(x, climatology_length)
  eps <- 1e-6
  x <- pmin(pmax(x, eps), 1 - eps)
  if (length(unique(x)) < 3L) return(NA_real_)
  m <- mean(x); v <- stats::var(x)
  if (!is.finite(v) || v <= 0) return(NA_real_)
  t <- m * (1 - m) / v - 1; t <- max(t, 2)
  alpha0 <- m * t; beta0 <- (1 - m) * t
  dbeta_custom <- function(x, a, b, log = TRUE) dbeta(x, shape1 = a, shape2 = b, log = log)
  fit <- try(MASS::fitdistr(x, densfun = dbeta_custom, start = list(a = alpha0, b = beta0)), silent = TRUE)
  if (!inherits(fit, "try-error")) {
    a <- unname(fit$estimate[["a"]]); b <- unname(fit$estimate[["b"]])
    Fvals <- pbeta(x, shape1 = a, shape2 = b)
  } else {
    Fvals <- ecdf(x)(x)
  }
  out <- if (return_latest) utils::tail(Fvals, 1L) else Fvals
  out_clamped <- pmin(pmax(out, 1e-12), 1 - 1e-12)
  z <- stats::qnorm(out_clamped)
  # Ops divergence from the research script: cap the standardized anomaly to
  # +/-3.09 (the 99.9th percentile). In hyper-arid pixels the per-pixel VWC
  # climatology has near-zero variance (sd < ~0.005 m3/m3), so a current value
  # just past the historical range saturates pbeta() to ~1 and the old code
  # returned qnorm(1-1e-12)=7.03 -- a meaningless "7-sigma" that dominated the
  # SW map. Capping keeps extreme pixels flagged-extreme without the artifact.
  pmin(pmax(z, -3.09), 3.09)
}

# Resolve a vwc_<date>.tif. Climatology years come from the finalized series
# (fresh final ensemble, then the drop history). In provisional mode the current
# target day is only in the provisional folder, so search that last.
resolve_vwc <- function(d) {
  fn   <- paste0("vwc_", as.character(d), ".tif")
  dirs <- c(P$ensemble_median_dir, P$history_median_dir)
  if (provisional) dirs <- c(dirs, P$prov_median_dir)
  for (dir in dirs) {
    pth <- file.path(dir, fn)
    if (file.exists(pth)) return(pth)
  }
  NA_character_
}

# Per-target-date SMI: stack the same month-day across clim_years, Beta-fit per pixel.
# SMI for one target day at timescale `n` days.
#   n = 1  -> VWC(D)                          (daily)
#   n > 1  -> mean VWC over [D-(n-1), D]       (trailing n-day mean)
# Climatology: the SAME n-day quantity ending on the same calendar day in each
# of the last clim_years years; Beta-fit per pixel -> standardized anomaly.
#
# Year-crossing: all windows use real date arithmetic, so an n-day window ending
# in early January reaches back into the prior December, and each year's anchor
# does likewise — every day resolved by its own vwc_<date>.tif. A year whose full
# n-day window isn't available (e.g. the earliest year reaching before the data
# start) is dropped; min_years_required guards the count.
smi_for_day <- function(date_of_interest, n = 1L) {
  stopifnot(inherits(date_of_interest, "Date"))
  n <- as.integer(n)
  md <- format(date_of_interest, "%m-%d")
  if (md == "02-29") {  # Feb-29 fallback
    for (alt in c("02-28", "03-01")) {
      cand <- as.Date(paste0(year(date_of_interest), "-", alt))
      if (!is.na(cand)) { date_of_interest <- cand; break }
    }
  }
  yr    <- year(date_of_interest)
  years <- seq(yr - (clim_years - 1L), yr)
  td    <- format(date_of_interest, "%m"); dd <- format(date_of_interest, "%d")

  layers <- list(); years_ok <- integer(0)
  for (Y in years) {
    anchor <- as.Date(sprintf("%04d-%s-%s", Y, td, dd))
    if (is.na(anchor)) next
    wdates <- seq(anchor - (n - 1L), anchor, by = "1 day")   # n days incl anchor (crosses years OK)
    wf <- vapply(wdates, resolve_vwc, character(1))
    if (any(is.na(wf))) next                                  # need ALL n days for this year
    yr_layer <- if (n == 1L) terra::rast(wf) else terra::app(terra::rast(wf), fun = mean, na.rm = TRUE)
    layers[[length(layers) + 1L]] <- yr_layer
    years_ok <- c(years_ok, Y)
  }
  if (length(layers) < min_years_required) {
    stop(glue("Only {length(layers)} of {clim_years} years have full {n}-day windows for {format(date_of_interest,'%Y-%m-%d')}; need >= {min_years_required}."))
  }
  message(glue("  n={n}d: {length(layers)} years ({paste(range(years_ok), collapse='-')}) on {cores} cores"))
  r_stack <- terra::rast(layers)
  cl <- parallel::makeCluster(cores)
  on.exit(try(parallel::stopCluster(cl), silent = TRUE), add = TRUE)
  parallel::clusterExport(cl, c("beta_fit_smi"), envir = environment())
  spi_rast <- terra::app(r_stack, beta_fit_smi, cores = cl)
  names(spi_rast) <- paste0("smi_", n, "d_", format(date_of_interest, "%Y_%m_%d"))
  spi_rast
}

# ---- target dates ----------------------------------------------------------
# SMI is costly per grid (per-pixel Beta fit), so default to the single newest
# day; pass --date for a specific list / backfill. Each grid uses its own
# 30-year same-month-day climatology including the current year.
if (!is.null(date_opt)) {
  target_dates <- sort(as.Date(strsplit(date_opt, ",")[[1]]))
} else if (provisional) {
  med <- list.files(P$prov_median_dir, pattern = "^vwc_\\d{4}-\\d{2}-\\d{2}\\.tif$")
  if (!length(med)) stop("No provisional median rasters in ", P$prov_median_dir, " (run 3_1/3_2 --leading first)")
  target_dates <- max(as.Date(str_extract(med, "\\d{4}-\\d{2}-\\d{2}")))   # latest nowcast day
} else {
  med <- list.files(P$ensemble_median_dir, pattern = "^vwc_\\d{4}-\\d{2}-\\d{2}\\.tif$")
  if (!length(med)) stop("No fresh ensemble median rasters in ", P$ensemble_median_dir)
  target_dates <- max(as.Date(str_extract(med, "\\d{4}-\\d{2}-\\d{2}")))   # latest finalized day
}
latest_date <- max(target_dates)
message("Target date(s): ", paste(target_dates, collapse = ", "))

# delivery product dirs — all Cloud Optimized GeoTIFFs (dated archive + latest)
suffix      <- if (provisional) "-provisional" else ""
vwc_med_out <- file.path(P$products_dir, paste0("vwc-median", suffix))
vwc_iqr_out <- file.path(P$products_dir, paste0("vwc-iqr",    suffix))
# SMI timescales (days): 1=daily, plus trailing n-day means. Per-timescale dir.
TIMESCALES  <- as.integer(strsplit(get_opt("--timescales", Sys.getenv("SM_TIMESCALES", "1,7,15,30")), ",")[[1]])
smi_dir_ts  <- function(ts) file.path(P$products_dir, paste0("smi-", ts, "d", suffix))
message("Timescales (days): ", paste(TIMESCALES, collapse = ", "))

mk_tags <- function(d, product, ts = NA) {
  tg <- c(valid_date  = as.character(d),
          day_of_year = as.character(lubridate::yday(d)),
          depth       = P$depth_flag,
          product     = product,
          status      = if (provisional) "provisional" else "final",
          clim_years  = as.character(clim_years))
  if (!is.na(ts)) tg <- c(tg, timescale_days = as.character(ts))
  tg
}
# Write a date-stamped COG and refresh the stable <stem>_latest.tif. The valid
# date is embedded in GeoTIFF metadata (metags), so `*_latest.tif` self-describes.
emit <- function(r, dir, stem, d, product, latest, ts = NA) {
  dated <- file.path(dir, glue("{stem}_{as.character(d)}.tif"))
  write_cog(r, dated, tags = mk_tags(d, product, ts))   # date (+timescale) via -mo
  if (latest) file.copy(dated, file.path(dir, glue("{stem}_latest.tif")), overwrite = TRUE)
  dated
}

# ---- compute + write COG products (per timescale; dated archive + latest) ---
for (d in target_dates) {
  d <- as.Date(d); is_latest <- (d == latest_date)
  message("\n=== Finalize ", d, " (", P$depth_flag, if (provisional) ", provisional" else "", ") ===")

  for (ts in TIMESCALES) {
    dated <- file.path(smi_dir_ts(ts), glue("smi_{as.character(d)}.tif"))
    # A FINAL SMI for a finalized day never changes — skip recompute if it exists
    # (keep *_latest.tif current). Provisional always recomputes (the nowcast
    # revises daily). Use --date to force a specific recompute.
    if (!provisional && file.exists(dated) && is.null(date_opt)) {
      if (is_latest) file.copy(dated, file.path(smi_dir_ts(ts), "smi_latest.tif"), overwrite = TRUE)
      message("  SMI ", ts, "d -> exists, skipped (final, unchanged)")
      next
    }
    r_smi <- smi_for_day(d, n = ts)
    out   <- emit(r_smi, smi_dir_ts(ts), "smi", d,
                  paste0("SMI_", ts, "d_standardized_anomaly_30yr_beta"), is_latest, ts)
    message("  SMI ", ts, "d -> ", basename(out), if (is_latest) " (+ smi_latest.tif)" else "")
    tf <- try(terra::tmpFiles(), silent = TRUE)
    if (!inherits(tf, "try-error") && length(tf)) suppressWarnings(file.remove(tf))
    gc()
  }

  # raw VWC delivery (once per day, timescale-independent)
  vwc_med <- resolve_vwc(d)
  vwc_iqr <- file.path(if (provisional) P$prov_iqr_dir else P$ensemble_iqr_dir,
                       paste0("vwc_", as.character(d), ".tif"))
  if (!is.na(vwc_med) && file.exists(vwc_med) && file.exists(vwc_iqr)) {
    emit(rast(vwc_med), vwc_med_out, "vwc", d, "VWC_ensemble_median", is_latest)
    emit(rast(vwc_iqr), vwc_iqr_out, "vwc", d, "VWC_ensemble_iqr",    is_latest)
    message("  VWC median+IQR COGs staged", if (is_latest) " (+ vwc_latest.tif)" else "")
  } else {
    message("  WARNING: raw VWC median/IQR for ", d, " not found — run R/3_2 first.")
  }
  gc()
}

# Prune graduated provisional products (date <= finalized edge) from all dirs.
if (provisional) {
  fin <- list.files(P$ensemble_median_dir, pattern = "^vwc_\\d{4}-\\d{2}-\\d{2}\\.tif$")
  if (length(fin)) {
    fe   <- max(as.Date(str_extract(fin, "\\d{4}-\\d{2}-\\d{2}")))
    dirs <- c(vapply(TIMESCALES, smi_dir_ts, character(1)), vwc_med_out, vwc_iqr_out)
    pr   <- prune_graduated(dirs, fe)
    message("Pruned ", pr, " graduated provisional product files (date <= ", fe, ").")
  }
}
message("\nFinalize done (depth_flag = ", P$depth_flag, ").")
