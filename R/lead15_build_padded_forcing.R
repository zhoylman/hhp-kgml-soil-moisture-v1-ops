#!/usr/bin/env Rscript
# Assemble the PADDED forcing dir for the lead-15 centered nowcast.
#   PAD_DIR = symlinks to real forcing [T-179..T]  +  LEAD synthetic future days [T+1..T+LEAD].
# Future-day fill (SM_PAD_FILL):
#   persist (DEFAULT) = repeat the last real day (T) forcing — "next 15 days look like today".
#                       Hindcast showed this ~HALVES the SMI error vs climatology (RMSE 0.14 vs
#                       0.29, corr 0.99) because soil moisture + rolling forcing are autocorrelated;
#                       also needs NO climatology store.
#   clim              = per-DOY climatology-future store (year pinned to the future day's year).
# After this, a leading window "ends" at T+LEAD, so band (180-LEAD) = T (today), computed in the
# model's good (non-edge) regime. Whole raster clamped to [0,1]. Prints T as the last stdout line.
#
# env: FORCING_REAL_DIR  PAD_DIR  SM_LEAD_PAD(15)  SM_PAD_FILL(persist)  CLIM_FUTURE_DIR(if fill=clim)
suppressPackageStartupMessages({ library(terra); library(stringr) })
REAL  <- Sys.getenv("FORCING_REAL_DIR"); CLIM <- Sys.getenv("CLIM_FUTURE_DIR")
PAD   <- Sys.getenv("PAD_DIR");          LEAD <- as.integer(Sys.getenv("SM_LEAD_PAD", "15"))
FILL  <- tolower(Sys.getenv("SM_PAD_FILL", "persist"))
stopifnot(dir.exists(REAL), nzchar(PAD))
if (FILL == "clim") stopifnot(dir.exists(CLIM))
YEAR_IDX <- 10L; Y0 <- 1979; Y1 <- 2023          # year-band min/max from the pretrain scalers

# latest real forcing date = T (today)
rf <- list.files(REAL, pattern = "^normalized-data-\\d{4}-\\d{2}-\\d{2}\\.tif$")
stopifnot(length(rf) > 0)
T  <- max(as.Date(str_extract(rf, "\\d{4}-\\d{2}-\\d{2}")))

unlink(PAD, recursive = TRUE); dir.create(PAD, recursive = TRUE, showWarnings = FALSE)

# 1) symlink the real past window [T-179 .. T] (only the days present)
for (d in seq(T - 179, T, by = "1 day")) {
  d <- as.Date(d, origin = "1970-01-01")
  src <- file.path(REAL, sprintf("normalized-data-%s.tif", d))
  if (file.exists(src)) file.symlink(normalizePath(src), file.path(PAD, basename(src)))
}

# 2) write the LEAD synthetic future days
clamp01 <- function(r) { r <- terra::ifel(r < 0, 0, r); terra::ifel(r > 1, 1, r) }
wopt <- list(filetype = "GTiff", datatype = "FLT4S",
             gdal = c("COMPRESS=LZW","BIGTIFF=IF_SAFER","TILED=YES"))
if (FILL == "persist") {
  # persistence: repeat the day-T forcing (already this year's; clamp for safety) for all future days
  rT <- clamp01(rast(file.path(REAL, sprintf("normalized-data-%s.tif", T))))
  for (j in seq_len(LEAD))
    writeRaster(rT, file.path(PAD, sprintf("normalized-data-%s.tif", T + j)), overwrite = TRUE, wopt = wopt)
} else {                                                                         # climatology-future store
  for (j in seq_len(LEAD)) {
    fd   <- T + j; md <- format(fd, "%m-%d")
    csrc <- file.path(CLIM, sprintf("clim-future-%s.tif", md))
    if (!file.exists(csrc)) csrc <- file.path(CLIM, "clim-future-02-28.tif")     # 02-29 fallback
    r <- rast(csrc)
    r[[YEAR_IDX]] <- min((as.integer(format(fd, "%Y")) - Y0) / (Y1 - Y0), 1)      # pin year, clamped <=1
    r <- clamp01(r)
    writeRaster(r, file.path(PAD, sprintf("normalized-data-%s.tif", fd)), overwrite = TRUE, wopt = wopt)
  }
}
cat(as.character(T), "\n")   # last line = T (today), for the caller's --date
