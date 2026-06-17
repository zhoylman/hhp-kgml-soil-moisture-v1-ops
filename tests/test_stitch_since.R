#!/usr/bin/env Rscript
# Regression test: stitch_fold(since=) must (a) bound processing to the recent
# window and (b) produce output bit-identical to a full stitch for days >= since.
# Guards against the bug where `since` only gated writes, so the whole multi-year
# center-60 history was re-read/blended every run (hours). Run:
#   Rscript tests/test_stitch_since.R

suppressPackageStartupMessages(library(terra))
repo <- normalizePath(file.path(dirname(sub("^--file=", "",
          grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE))), ".."))
source(file.path(repo, "R", "sm_smoothing_utils.R"))

ok <- 0L; check <- function(c,m){ if(!isTRUE(c)) stop("FAIL: ",m,call.=FALSE); ok<<-ok+1L; cat("  ok -",m,"\n") }

tmp <- tempfile("ss"); dir.create(tmp); cdir <- file.path(tmp,"center"); dir.create(cdir)
dends <- as.Date("2020-01-31") + 30*(0:13)            # 14 chunks, 30-day stride
set.seed(7)
for (i in seq_along(dends)) {                         # index-iterate: keeps Date class
  de <- dends[i]
  r <- rast(nrows=32,ncols=32,nlyrs=60,xmin=-125,xmax=-120,ymin=45,ymax=49); values(r) <- runif(32*32*60)
  writeRaster(r, file.path(cdir, paste0("pred-center60-", as.character(de), ".tif")),
              overwrite=TRUE, wopt=list(datatype="FLT4S", gdal=c("COMPRESS=LZW","TILED=YES")))
}
full <- file.path(tmp,"full"); sinc <- file.path(tmp,"since"); since <- as.Date("2020-09-01")
stitch_fold(cdir, full, since = NULL)                 # reference full stitch
stitch_fold(cdir, sinc, since = since)                # bounded stitch

prod   <- list.files(sinc, pattern="^vwc_\\d{4}-\\d{2}-\\d{2}\\.tif$")
pdates <- as.Date(stringr::str_extract(prod, "\\d{4}-\\d{2}-\\d{2}"))
check(length(prod) > 0,              "bounded stitch produced output")
check(all(pdates >= since),          "bounded stitch wrote only days >= since")
worst <- 0
for (f in prod) worst <- max(worst, max(abs(values(rast(file.path(sinc,f))) -
                                           values(rast(file.path(full,f)))), na.rm=TRUE))
check(worst == 0,                    "days >= since are bit-identical to a full stitch")

unlink(tmp, recursive=TRUE)
cat(sprintf("\nALL %d ASSERTIONS PASSED\n", ok))
