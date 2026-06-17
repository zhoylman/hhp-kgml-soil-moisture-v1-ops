##############################################################
# 2_3-build-climatology-future-forcing.R
#
# Build the per-month-day CLIMATOLOGY-FUTURE forcing used by the lead-15 padded
# nowcast (see provisional-leading-bias). For each month-day MM-DD, write the
# per-band MEAN of the historical normalized forcing across CLIM_YEARS. The
# daily run fills the 15 synthetic future days of its padded window from this
# store (real forecast forcing can replace it later — v1.5).
#
# This is a ONE-TIME (or occasional) build: pure averaging of existing forcing,
# NO inference. ~366 files, 61-band each. The `year` band is left as the
# climatological mean here and OVERRIDDEN to the current year at runtime (year
# is ~constant per day and its effect is tiny, but we keep the store year-agnostic
# so it is reusable across calendar years).
#
# Usage:
#   CLIM_SRC_DIR=/data/ssd4/.../historical-forcing-data-normalized \
#   Rscript R/2_3-build-climatology-future-forcing.R
##############################################################
suppressPackageStartupMessages({ library(terra); library(stringr); library(furrr); library(future) })
terraOptions(memfrac = 0.3)   # lower per-worker memfrac since many workers run concurrently

# Source = full historical normalized forcing (research host: ssd4). Override via env.
SRC <- Sys.getenv("CLIM_SRC_DIR",
                  "/data/ssd4/soil-moisture-ml-inference/inference-rasters/historical-forcing-data-normalized")
OUT <- Sys.getenv("CLIM_FUTURE_DIR",
                  file.path(Sys.getenv("INFER_OUT_ROOT",
                            "/data/ssd3/hhp-kgml-soil-moisture-ops-outputs"), "clim-future-forcing"))
y0  <- as.integer(Sys.getenv("CLIM_YEAR_FROM", "1997"))
y1  <- as.integer(Sys.getenv("CLIM_YEAR_TO",   "2025"))
clim_years <- y0:y1
NB <- 61L
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
stopifnot(dir.exists(SRC))
message("clim-future build | src=", SRC, " | out=", OUT, " | years=", y0, "-", y1)

# Enumerate all 366 month-days from a leap year (2024) so 02-29 is included.
mmdd <- format(seq(as.Date("2024-01-01"), as.Date("2024-12-31"), by = "1 day"), "%m-%d")

# Each month-day is fully independent -> fan across cores. terra calls are
# namespaced so multisession workers load it without an explicit library().
build_one <- function(md) {
  outf <- file.path(OUT, sprintf("clim-future-%s.tif", md))
  if (file.exists(outf)) return("skip")                          # resume-safe
  files <- file.path(SRC, sprintf("normalized-data-%d-%s.tif", clim_years, md))
  files <- files[file.exists(files)]
  if (!length(files)) return("nosrc")
  allr <- terra::rast(files)                              # nfiles*61 layers, grouped by file
  idx  <- rep(seq_len(NB), times = length(files))         # band index repeating per file
  acc  <- terra::tapp(allr, idx, fun = mean, na.rm = TRUE)# per-band mean across years -> 61 layers
  names(acc) <- names(terra::rast(files[1]))
  tmp <- paste0(outf, ".tmp")                             # write-then-rename = atomic (resume-safe)
  terra::writeRaster(acc, tmp, overwrite = TRUE,
              wopt = list(filetype = "GTiff", datatype = "FLT4S",   # explicit: .tif.tmp can't be guessed
                          gdal = c("COMPRESS=LZW","BIGTIFF=IF_SAFER","TILED=YES")))
  file.rename(tmp, outf)
  "ok"
}

workers <- as.integer(Sys.getenv("CLIM_WORKERS", "16"))
t0 <- Sys.time()
if (workers > 1L) {
  message("parallel build with ", workers, " workers")
  plan(multisession, workers = workers)
  res <- furrr::future_map_chr(mmdd, build_one, .options = furrr::furrr_options(seed = TRUE))
  plan(sequential)
} else {
  res <- vapply(mmdd, build_one, character(1))
}
message(sprintf("clim-future build DONE: ok=%d skip=%d nosrc=%d (of %d) in %s, %.1f min",
                sum(res == "ok"), sum(res == "skip"), sum(res == "nosrc"), length(mmdd), OUT,
                as.numeric(difftime(Sys.time(), t0, units = "mins"))))
