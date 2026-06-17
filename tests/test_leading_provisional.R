#!/usr/bin/env Rscript
# Unit tests for the leading-edge / provisional helpers in R/sm_smoothing_utils.R.
# Deterministic (no GPU): validates band extraction, provisional ensembling, and
# graduation pruning. Run: Rscript tests/test_leading_provisional.R

suppressPackageStartupMessages(library(terra))
repo <- normalizePath(file.path(dirname(sub("^--file=", "",
          grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE))), ".."))
source(file.path(repo, "R", "sm_smoothing_utils.R"))

ok <- 0L; check <- function(c, m){ if(!isTRUE(c)) stop("FAIL: ", m, call.=FALSE); ok<<-ok+1L; cat("  ok -", m, "\n") }

tmp <- tempfile("lead"); dir.create(tmp)
F <- as.Date("2026-03-20")
mk <- function(seed){ set.seed(seed)
  r <- rast(nrows=32, ncols=32, nlyrs=180, xmin=-125, xmax=-120, ymin=45, ymax=49)
  values(r) <- runif(32*32*180); r }

# extract_leading: bands 61:180 -> 120 days [F-119, F]
lead_paths <- character(0)
for (f in 1:3) {
  p180 <- file.path(tmp, paste0("p180_", f, ".tif")); writeRaster(mk(f), p180, overwrite=TRUE)
  lp   <- file.path(tmp, paste0("lead_", f, ".tif")); extract_leading(p180, lp, F)
  if (f == 1) {
    nm <- names(rast(lp))
    check(nlyr(rast(lp)) == 120,            "extract_leading -> 120 bands")
    check(nm[1]   == "vwc_2025-11-21",      "first band == F-119")
    check(nm[120] == paste0("vwc_", F),     "last band == F")
  }
  lead_paths <- c(lead_paths, lp)
}

# ensemble_provisional: only days strictly after the finalized edge
md <- file.path(tmp, "med"); iq <- file.path(tmp, "iqr")
w <- ensemble_provisional(lead_paths, F, since_excl = F - 89, median_dir = md, iqr_dir = iq)
check(length(w) == 89,        "provisional writes 89 days (F-88 .. F)")
check(min(w) == F - 88,       "earliest provisional == F-88 (just after edge)")
check(max(w) == F,            "latest provisional == F")
check(length(list.files(iq, pattern="vwc_")) == 89, "IQR written for all provisional days")

# prune_graduated: drop days <= a newer finalized edge
n <- prune_graduated(c(md, iq), finalized_edge = F - 30)
check(n == 118,               "pruned 59 median + 59 iqr graduated days")
check(length(list.files(md, pattern="vwc_")) == 30, "30 provisional days remain (F-29 .. F)")

unlink(tmp, recursive = TRUE)
cat(sprintf("\nALL %d ASSERTIONS PASSED\n", ok))
