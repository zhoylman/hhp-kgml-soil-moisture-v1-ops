##############################################################
# 2_2-compute-normalized-forcing.R
#
# Phase 2b: build the daily, normalized 61-band forcing rasters that the model
# consumes. One BigTIFF per day: normalized-data-YYYY-MM-DD.tif.
#
# Band order (frozen — must match the model's input channels exactly):
#   bands  1-27 : dynamic GRIDMET snapshots + year + rolling pr/pet sums (7/15/
#                 30/60/365/730d) + deficits (15/30/60/365/730d)
#   bands 28-60 : 33 aligned static predictors (PRISM, terrain, SSURGO, POLARIS,
#                 latitude, longitude) read from the data drop's aligned stack
#   band  61    : circular_yday = (sin(2*pi*yday/365)+1)/2  (NOT normalized)
# All bands except circular_yday are min-max normalized with the PRETRAIN
# scalers from the drop.
#
# Ported from research R/5_1-compute-historical-forcing.R. Differences:
#   - paths come from env (R/sm_ops_paths.R); GRIDMET from $GRIDMET_OUT_DIR.
#   - the 33-band static stack is read PRE-ALIGNED from the drop
#     (config/static aligned stack), not re-aligned each run.
#   - --from/--to restrict the date range for incremental daily runs; outputs
#     are always overwritten (never skipped) so a GridMET refresh propagates.
#
# Usage:
#   DEPTH_FLAG=shallow Rscript R/2_2-compute-normalized-forcing.R               # all viable dates (>=730d history)
#   Rscript R/2_2-compute-normalized-forcing.R --from 2025-03-01 --to 2025-09-03
#   Rscript R/2_2-compute-normalized-forcing.R --ncores 16
##############################################################

suppressPackageStartupMessages({
  library(tidyverse)
  library(terra)
  library(glue)
  library(lubridate)
  library(foreach)
  library(doSNOW)
  library(parallel)
  library(readr)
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

# ---- CLI -------------------------------------------------------------------
args <- commandArgs(trailingOnly = TRUE)
get_opt <- function(flag, default = NULL) {
  if (flag %in% args) { i <- which(args == flag); if (i + 1 > length(args)) stop(flag, " needs a value"); return(args[i + 1]) }
  default
}
depth_opt <- get_opt("--depth"); if (!is.null(depth_opt)) Sys.setenv(DEPTH_FLAG = depth_opt)
from_opt <- get_opt("--from"); to_opt <- get_opt("--to")
ncores   <- as.integer(get_opt("--ncores", "16"))

P <- sm_ops_paths()
gridmet_dir   <- P$gridmet_dir
out_daily_dir <- P$forcing_dir
dir.create(out_daily_dir, recursive = TRUE, showWarnings = FALSE)
terraOptions(progress = 1)

stopifnot(file.exists(P$static_stack_path))
stopifnot(file.exists(P$minmax_seq), file.exists(P$minmax_static))

# ---- helpers (verbatim from research 5_1) ----------------------------------
read_gridmet_with_names <- function(dir, time_col = "datetime") {
  ncs   <- list.files(dir, pattern = "^gridmet_.*\\.nc$", full.names = TRUE)
  times <- list.files(dir, pattern = "^gridmet_.*_time\\.csv$", full.names = TRUE)
  stem  <- function(p) str_remove(basename(p), "(\\.nc|_time\\.csv)$")
  time_lookup <- set_names(times, stem(times))
  rasters <- map(ncs, function(nc_path) {
    s <- stem(nc_path); time_csv <- time_lookup[[s]]
    if (is.null(time_csv)) { warning("No matching *_time.csv for ", basename(nc_path)); return(NULL) }
    tdf <- suppressMessages(readr::read_csv(time_csv, show_col_types = FALSE))
    stopifnot(time_col %in% names(tdf))
    nm_chr <- as.character(tdf[[time_col]])
    r <- terra::rast(nc_path)
    if (terra::nlyr(r) == length(nm_chr)) names(r) <- nm_chr
    r
  })
  names(rasters) <- basename(ncs)
  rasters[!vapply(rasters, is.null, logical(1))]
}
names_to_dates <- function(r) as.Date(sub(" .*", "", names(r)))

circular_yday_raster <- function(template, d) {
  angle <- 2 * pi * lubridate::yday(d) / 365
  val   <- (sin(angle) + 1) / 2
  out   <- (template[[1]] * 0) + val
  names(out) <- "circular_yday"
  out
}
normalize_stack <- function(r, mm_df, skip = c("circular_yday"), clamp01 = FALSE) {
  stopifnot(inherits(r, "SpatRaster"))
  lyr_out <- lapply(names(r), function(nm) {
    lyr <- r[[nm]]
    if (nm %in% skip) return(lyr)
    mn <- mm_df$value[mm_df$name == nm & mm_df$min_max_id == "min"]
    mx <- mm_df$value[mm_df$name == nm & mm_df$min_max_id == "max"]
    if (length(mn) == 0 || length(mx) == 0 || any(is.na(c(mn, mx))) || isTRUE(all.equal(mn, mx))) return(lyr)
    out <- (lyr - mn) / (mx - mn)
    if (clamp01) { out <- terra::ifel(out < 0, 0, out); out <- terra::ifel(out > 1, 1, out) }
    out
  })
  out <- terra::rast(lyr_out); names(out) <- names(r); out
}

# ---- discover GRIDMET + target dates ---------------------------------------
gm_tmp <- read_gridmet_with_names(gridmet_dir)
vars_needed <- c("gridmet_bi.nc","gridmet_fm100.nc","gridmet_fm1000.nc",
                 "gridmet_pet.nc","gridmet_pr.nc","gridmet_srad.nc",
                 "gridmet_tmmn.nc","gridmet_tmmx.nc","gridmet_vpd.nc")
missing_vars <- setdiff(vars_needed, names(gm_tmp))
if (length(missing_vars)) stop("Missing GRIDMET products: ", paste(missing_vars, collapse = ", "))

date_lists_needed <- lapply(gm_tmp[vars_needed], names_to_dates)
common_dates <- Reduce(intersect, date_lists_needed)
if (!inherits(common_dates, "Date")) common_dates <- as.Date(common_dates, origin = "1970-01-01")
common_dates <- sort(common_dates)

min_needed   <- 730L - 1L
target_dates <- common_dates[common_dates >= (min(common_dates) + min_needed)]
if (!is.null(from_opt)) target_dates <- target_dates[target_dates >= as.Date(from_opt)]
if (!is.null(to_opt))   target_dates <- target_dates[target_dates <= as.Date(to_opt)]
if (!length(target_dates)) stop("No target dates after applying --from/--to and the 730-day history requirement.")

message(sprintf("Target date span: %s .. %s (%d days)",
                format(min(target_dates), "%Y-%m-%d"),
                format(max(target_dates), "%Y-%m-%d"), length(target_dates)))

# ---- load static stack (pre-aligned, from drop) + min-max ------------------
static_stack_path <- P$static_stack_path
mm_seq    <- readr::read_csv(P$minmax_seq,    show_col_types = FALSE)
mm_static <- readr::read_csv(P$minmax_static, show_col_types = FALSE)
min_max_data <- bind_rows(mm_seq, mm_static)

# ---- parallel setup --------------------------------------------------------
cl <- makeCluster(ncores)
registerDoSNOW(cl)
clusterExport(cl, c("gridmet_dir"), envir = environment())
clusterEvalQ(cl, {
  library(terra); library(readr); library(purrr); library(stringr); library(lubridate)
  terraOptions(progress = 0)
  read_gridmet_with_names <- function(dir, time_col = "datetime") {
    ncs   <- list.files(dir, pattern = "^gridmet_.*\\.nc$", full.names = TRUE)
    times <- list.files(dir, pattern = "^gridmet_.*_time\\.csv$", full.names = TRUE)
    stem  <- function(p) stringr::str_remove(basename(p), "(\\.nc|_time\\.csv)$")
    time_lookup <- purrr::set_names(times, stem(times))
    rasters <- purrr::map(ncs, function(nc_path) {
      s <- stem(nc_path); time_csv <- time_lookup[[s]]
      if (is.null(time_csv)) return(NULL)
      tdf <- suppressMessages(readr::read_csv(time_csv, show_col_types = FALSE))
      nm  <- as.character(tdf[["datetime"]])
      r   <- terra::rast(nc_path)
      if (terra::nlyr(r) == length(nm)) names(r) <- nm
      r
    })
    names(rasters) <- basename(ncs)
    rasters[!vapply(rasters, is.null, logical(1))]
  }
  names_to_dates <- function(r) as.Date(sub(" .*", "", names(r)))
  layer_at_date <- function(r, d) {
    d <- as.Date(d); ds <- names_to_dates(r); idx <- which(ds == d)
    if (!length(idx)) stop(sprintf("Layer not found for date %s (avail %s..%s)", as.character(d), as.character(min(ds, na.rm=TRUE)), as.character(max(ds, na.rm=TRUE))))
    r[[idx]]
  }
  sum_prev_n_by_date <- function(r, d, n) {
    d <- as.Date(d); ds <- names_to_dates(r)
    ok <- which(ds <= d & ds > d - n)
    if (!length(ok)) stop(sprintf("No layers in window [%s..%s]", as.character(d - n + 1), as.character(d)))
    terra::app(r[[ok]], 'sum', na.rm = TRUE)
  }
  .GRID <<- read_gridmet_with_names(gridmet_dir)
  TRUE
})
clusterExport(cl, c("static_stack_path", "min_max_data", "circular_yday_raster",
                    "out_daily_dir", "normalize_stack"), envir = environment())

pb <- utils::txtProgressBar(min = 0, max = length(target_dates), style = 3)
progress <- function(n) utils::setTxtProgressBar(pb, n)
opts <- list(progress = progress)

# ---- daily feature generation ----------------------------------------------
message("Writing daily forcing to: ", out_daily_dir)
t0 <- Sys.time()
res <- foreach(d_i = seq_along(target_dates), .options.snow = opts,
               .packages = c("terra", "lubridate", "glue")) %dopar% {
  d  <- target_dates[[d_i]]
  gm <- .GRID

  bi     <- layer_at_date(gm[["gridmet_bi.nc"]],     d); names(bi)    <- "bi"
  fm100  <- layer_at_date(gm[["gridmet_fm100.nc"]],  d); names(fm100) <- "fm100"
  fm1000 <- layer_at_date(gm[["gridmet_fm1000.nc"]], d); names(fm1000)<- "fm1000"
  pet    <- layer_at_date(gm[["gridmet_pet.nc"]],    d); names(pet)   <- "pet"
  pr     <- layer_at_date(gm[["gridmet_pr.nc"]],     d); names(pr)    <- "pr"
  srad   <- layer_at_date(gm[["gridmet_srad.nc"]],   d); names(srad)  <- "srad"
  tmmn   <- layer_at_date(gm[["gridmet_tmmn.nc"]],   d); names(tmmn)  <- "tmmn"
  tmmx   <- layer_at_date(gm[["gridmet_tmmx.nc"]],   d); names(tmmx)  <- "tmmx"
  vpd    <- layer_at_date(gm[["gridmet_vpd.nc"]],    d); names(vpd)   <- "vpd"

  year <- (vpd * 0) + lubridate::year(d); names(year) <- "year"

  pr_7    <- sum_prev_n_by_date(gm[["gridmet_pr.nc"]],  d, 7);   names(pr_7)   <- "precip_roll_sum_short_short"
  pet_7   <- sum_prev_n_by_date(gm[["gridmet_pet.nc"]], d, 7);   names(pet_7)  <- "pet_roll_sum_short_short"
  pr_15   <- sum_prev_n_by_date(gm[["gridmet_pr.nc"]],  d, 15);  names(pr_15)  <- "precip_roll_sum_short"
  pet_15  <- sum_prev_n_by_date(gm[["gridmet_pet.nc"]], d, 15);  names(pet_15) <- "pet_roll_sum_short"
  pr_30   <- sum_prev_n_by_date(gm[["gridmet_pr.nc"]],  d, 30);  names(pr_30)  <- "precip_roll_sum"
  pet_30  <- sum_prev_n_by_date(gm[["gridmet_pet.nc"]], d, 30);  names(pet_30) <- "pet_roll_sum"
  pr_60   <- sum_prev_n_by_date(gm[["gridmet_pr.nc"]],  d, 60);  names(pr_60)  <- "precip_roll_sum_mid"
  pet_60  <- sum_prev_n_by_date(gm[["gridmet_pet.nc"]], d, 60);  names(pet_60) <- "pet_roll_sum_mid"
  pr_365  <- sum_prev_n_by_date(gm[["gridmet_pr.nc"]],  d, 365); names(pr_365) <- "precip_roll_sum_long"
  pet_365 <- sum_prev_n_by_date(gm[["gridmet_pet.nc"]], d, 365); names(pet_365)<- "pet_roll_sum_long"
  pr_730  <- sum_prev_n_by_date(gm[["gridmet_pr.nc"]],  d, 730); names(pr_730) <- "precip_roll_sum_long_long"
  pet_730 <- sum_prev_n_by_date(gm[["gridmet_pet.nc"]], d, 730); names(pet_730)<- "pet_roll_sum_long_long"

  def_short     <- pr_15  - pet_15 ; names(def_short)     <- "def_short"
  def_30        <- pr_30  - pet_30 ; names(def_30)        <- "def"
  def_mid       <- pr_60  - pet_60 ; names(def_mid)       <- "def_mid"
  def_long      <- pr_365 - pet_365; names(def_long)      <- "def_long"
  def_long_long <- pr_730 - pet_730; names(def_long_long) <- "def_long_long"

  circ <- circular_yday_raster(vpd, d)

  dynamic_list <- list(
    bi = bi, fm100 = fm100, fm1000 = fm1000, pet = pet, pr = pr, srad = srad,
    tmmn = tmmn, tmmx = tmmx, vpd = vpd, year = year,
    precip_roll_sum_short_short = pr_7,  pet_roll_sum_short_short = pet_7,
    precip_roll_sum_short       = pr_15, pet_roll_sum_short       = pet_15,
    precip_roll_sum             = pr_30, pet_roll_sum             = pet_30,
    precip_roll_sum_mid         = pr_60, pet_roll_sum_mid         = pet_60,
    precip_roll_sum_long        = pr_365,pet_roll_sum_long        = pet_365,
    precip_roll_sum_long_long   = pr_730,pet_roll_sum_long_long   = pet_730,
    def_short = def_short, def = def_30, def_mid = def_mid,
    def_long = def_long, def_long_long = def_long_long
  )
  dynamic_stack <- terra::rast(dynamic_list); names(dynamic_stack) <- names(dynamic_list)
  static_stack  <- terra::rast(static_stack_path)
  full_stack    <- c(dynamic_stack, static_stack, circ)
  # clamp01: keep model inputs inside the [0,1] training support (the model was
  # trained on min-max-normalized data, so out-of-range = extrapolation). Measured
  # safe: only `year` is systematically >1 (capped at the 2023 training max, which
  # stops its year-on-year extrapolation); all other bands exceed [0,1] only rarely
  # (<0.6% of pixels) and tinily, so this is a no-op on normal data. Set
  # SM_FORCING_CLAMP01=FALSE to reproduce the (unclamped) research output for parity.
  clamp01_on    <- !identical(toupper(Sys.getenv("SM_FORCING_CLAMP01", "TRUE")), "FALSE")
  full_norm     <- normalize_stack(full_stack, mm_df = min_max_data, clamp01 = clamp01_on)

  out_path <- glue("{out_daily_dir}/normalized-data-{as.character(d)}.tif")
  terra::writeRaster(full_norm, out_path, overwrite = TRUE,
                     wopt = list(datatype = "FLT4S", gdal = c("COMPRESS=LZW","BIGTIFF=IF_SAFER")))

  tf <- try(terra::tmpFiles(), silent = TRUE)
  if (!inherits(tf, "try-error") && length(tf)) suppressWarnings(file.remove(tf))
  NULL
}
close(pb)
stopCluster(cl)
message("Daily forcing finished in ", round(difftime(Sys.time(), t0, units = "mins"), 1), " minutes.")
