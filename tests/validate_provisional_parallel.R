#!/usr/bin/env Rscript
# Parity check: the parallelized ensemble_provisional() must reproduce the
# sequential output BIT-FOR-BIT. Run AFTER a normal `--leading` 3_2 has written
# the production provisional dirs (the sequential ground truth). This re-runs
# the (now parallel) ensemble into a TEMP dir and compares pixel values.
#
#   DEPTH_FLAG=middle Rscript tests/validate_provisional_parallel.R [workers]
suppressPackageStartupMessages({ library(terra); library(stringr); library(furrr) })

REPO <- normalizePath(file.path(dirname(sub("^--file=", "",
  grep("^--file=", commandArgs(FALSE), value = TRUE))), ".."))
source(file.path(REPO, "R", "sm_ops_paths.R"))
source(file.path(REPO, "R", "sm_smoothing_utils.R"))

workers <- as.integer(c(commandArgs(TRUE), "32")[1])
P <- sm_ops_paths()
cat("Depth:", P$depth_flag, "| workers:", workers, "\n")

# Rebuild lead_paths exactly as 3_2 does.
lfolds <- list.dirs(P$leading_center_dir, recursive = FALSE, full.names = FALSE)
lfolds <- lfolds[grepl("^fold_\\d+$", lfolds)]
stopifnot(length(lfolds) > 0)
lead_paths <- vapply(lfolds, function(f) {
  g <- list.files(file.path(P$leading_center_dir, f),
                  pattern = "^pred-leading-\\d{4}-\\d{2}-\\d{2}\\.tif$", full.names = TRUE)
  g[which.max(as.Date(str_extract(basename(g), "\\d{4}-\\d{2}-\\d{2}")))]
}, character(1))
F   <- max(as.Date(str_extract(basename(lead_paths), "\\d{4}-\\d{2}-\\d{2}")))
fin <- list.files(P$ensemble_median_dir, pattern = "^vwc_\\d{4}-\\d{2}-\\d{2}\\.tif$")
finalized_edge <- if (length(fin)) max(as.Date(str_extract(fin, "\\d{4}-\\d{2}-\\d{2}"))) else (F - 120)
cat("F =", as.character(F), "| finalized_edge =", as.character(finalized_edge), "\n")

tmp_med <- file.path(tempdir(), "prov-check-median")
tmp_iqr <- file.path(tempdir(), "prov-check-iqr")
unlink(c(tmp_med, tmp_iqr), recursive = TRUE)

written <- ensemble_provisional(lead_paths, F, finalized_edge, tmp_med, tmp_iqr, workers = workers)
cat("Re-computed (parallel) days:", length(written), "\n")

cmp <- function(seq_dir, par_dir, label) {
  worst <- 0; n <- 0L; miss <- 0L
  for (d in as.character(written)) {
    fa <- file.path(seq_dir, paste0("vwc_", d, ".tif"))
    fb <- file.path(par_dir, paste0("vwc_", d, ".tif"))
    if (!file.exists(fa)) { miss <- miss + 1L; next }
    va <- values(rast(fa)); vb <- values(rast(fb))
    dmax <- max(abs(va - vb), na.rm = TRUE)
    nadiff <- sum(is.na(va) != is.na(vb))
    worst <- max(worst, dmax); n <- n + 1L
    if (dmax > 0 || nadiff > 0) cat(sprintf("  DIFF %s %s: maxabs=%g NA-mismatch=%d\n", label, d, dmax, nadiff))
  }
  cat(sprintf("[%s] compared %d days | missing-in-seq %d | worst |diff| = %g\n", label, n, miss, worst))
  worst == 0 && miss == 0
}

ok_m <- cmp(P$prov_median_dir, tmp_med, "median")
ok_i <- cmp(P$prov_iqr_dir,    tmp_iqr, "iqr")
unlink(c(tmp_med, tmp_iqr), recursive = TRUE)
if (ok_m && ok_i) cat("\nPARITY OK — parallel == sequential, bit-for-bit.\n") else {
  cat("\nPARITY FAILED.\n"); quit(save = "no", status = 1)
}
