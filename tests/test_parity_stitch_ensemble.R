#!/usr/bin/env Rscript
# Parity test (deterministic, no GPU): prove the shared smoothing module
# reproduces the research pipeline's stitch + ensemble bit-for-bit.
#
#   (A) STITCH: feed a contiguous block of research per-fold center-60 chunks
#       through stitch_fold() and compare the interior daily rasters against
#       research predictions-smoothed-daily-<depth>/<fold>.
#   (B) ENSEMBLE: feed the 10 folds' research smoothed daily rasters for one
#       date through ensemble_one_day() and compare median/IQR against research
#       ensemble-smoothed-daily-<depth>/{median,iqr}.
#
# Reads research outputs in place (RESEARCH_SM_BASE); writes only to a tempdir.
# Run: Rscript tests/test_parity_stitch_ensemble.R [shallow|middle]

suppressPackageStartupMessages({ library(terra); library(stringr) })

repo <- normalizePath(file.path(dirname(sub("^--file=", "",
          grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE))), ".."))
source(file.path(repo, "R", "sm_smoothing_utils.R"))

RES_BASE <- Sys.getenv("RESEARCH_SM_BASE", "/data/ssd3/soil-moisture-ml-inference")
depth    <- (function(a) if (length(a)) a[1] else "shallow")(commandArgs(trailingOnly = TRUE))
fold     <- "fold_1"

center_root   <- file.path(RES_BASE, paste0("predictions-center60-", depth))
smoothed_root <- file.path(RES_BASE, paste0("predictions-smoothed-daily-", depth))
ens_med_root  <- file.path(RES_BASE, paste0("ensemble-smoothed-daily-", depth), "median")
ens_iqr_root  <- file.path(RES_BASE, paste0("ensemble-smoothed-daily-", depth), "iqr")
for (d in c(center_root, smoothed_root, ens_med_root, ens_iqr_root))
  if (!dir.exists(d)) stop("Research dir missing: ", d)

max_abs_diff <- function(a, b) {
  va <- values(rast(a)); vb <- values(rast(b))
  both_na <- is.na(va) & is.na(vb)
  d <- abs(va - vb); d[both_na] <- 0
  max(d, na.rm = TRUE)
}

cat("=============================================================\n")
cat("Parity test — depth:", depth, "| research base:", RES_BASE, "\n")
cat("=============================================================\n")

# ---------------- (A) STITCH PARITY ----------------------------------------
cat("\n[A] STITCH parity (fold =", fold, ")\n")
cf <- list.files(file.path(center_root, fold),
                 pattern = "^pred-center60-\\d{4}-\\d{2}-\\d{2}\\.tif$", full.names = TRUE)
cf <- cf[order(as.Date(str_extract(basename(cf), "\\d{4}-\\d{2}-\\d{2}")))]
if (length(cf) < 8) stop("Need >= 8 center-60 windows; found ", length(cf))

# pick 8 contiguous windows from the middle of the record
mid <- length(cf) %/% 2
sub_idx <- mid:(mid + 7)
subset  <- cf[sub_idx]
sub_ends <- as.Date(str_extract(basename(subset), "\\d{4}-\\d{2}-\\d{2}"))
cat("  using windows ending:", paste(format(sub_ends), collapse = ", "), "\n")

# stitch_fold reads every file in its input dir -> stage only the subset
tmp <- tempfile("parity-"); dir.create(tmp)
tmp_center <- file.path(tmp, "center"); dir.create(tmp_center)
tmp_smooth <- file.path(tmp, "smooth")
for (f in subset) file.symlink(normalizePath(f), file.path(tmp_center, basename(f)))

stitch_fold(tmp_center, tmp_smooth, w = gaussian_weights())

# Interior dates: those produced by the middle windows are fully determined by
# the subset's neighbours (drop the first window's lead and last window's tail).
produced <- list.files(tmp_smooth, pattern = "^vwc_.*\\.tif$")
pdates <- sort(as.Date(str_extract(produced, "\\d{4}-\\d{2}-\\d{2}")))
interior <- pdates[pdates > (sub_ends[2] - 119) & pdates < (sub_ends[length(sub_ends)] - 60)]
cat("  produced", length(pdates), "days;", length(interior), "interior days to compare\n")

worst <- 0; n_ok <- 0; n_cmp <- 0; missing <- 0
for (dt in interior) {
  dt <- as.Date(dt)
  ops_f <- file.path(tmp_smooth, paste0("vwc_", dt, ".tif"))
  res_f <- file.path(smoothed_root, fold, paste0("vwc_", dt, ".tif"))
  if (!file.exists(res_f)) { missing <- missing + 1; next }
  d <- max_abs_diff(ops_f, res_f)
  n_cmp <- n_cmp + 1; worst <- max(worst, d); if (d == 0) n_ok <- n_ok + 1
}
cat(sprintf("  compared %d interior days | exact matches: %d | worst |diff|: %g | research-missing: %d\n",
            n_cmp, n_ok, worst, missing))
stitch_pass <- (n_cmp > 0 && worst == 0)
cat("  STITCH:", if (stitch_pass) "PASS (bit-for-bit)" else "FAIL", "\n")

# ---------------- (B) ENSEMBLE PARITY --------------------------------------
cat("\n[B] ENSEMBLE parity\n")
folds <- list.dirs(smoothed_root, recursive = FALSE, full.names = FALSE)
folds <- folds[grepl("^fold_\\d+$", folds)]
# Choose a date present in research ensemble median AND in ALL folds' smoothed.
# Use fast filename intersection (no raster reads); pick a solidly interior date.
# NB: iterate via character, not a Date vector (for-over-Date coerces to numeric).
date_set <- function(dir) as.character(str_extract(
  list.files(dir, pattern = "^vwc_\\d{4}-\\d{2}-\\d{2}\\.tif$"), "\\d{4}-\\d{2}-\\d{2}"))
common <- Reduce(intersect, lapply(file.path(smoothed_root, folds), date_set))
common <- sort(intersect(common, date_set(ens_med_root)))
if (!length(common)) stop("No date with all folds' smoothed + ensemble median present.")
pick <- as.Date(common[length(common) %/% 2])
cat("  (", length(common), "dates present in all", length(folds), "folds + ensemble)\n")
cat("  date:", format(pick), "| folds:", length(folds), "\n")

paths <- file.path(smoothed_root, folds, paste0("vwc_", pick, ".tif"))
ens_out <- file.path(tmp, "ens"); dir.create(ens_out)
om <- file.path(ens_out, "median"); oi <- file.path(ens_out, "iqr")
dir.create(om); dir.create(oi)
ensemble_one_day(pick, paths, om, oi)

d_med <- max_abs_diff(file.path(om, paste0("vwc_", pick, ".tif")),
                      file.path(ens_med_root, paste0("vwc_", pick, ".tif")))
d_iqr <- max_abs_diff(file.path(oi, paste0("vwc_", pick, ".tif")),
                      file.path(ens_iqr_root, paste0("vwc_", pick, ".tif")))
cat(sprintf("  median worst |diff|: %g | IQR worst |diff|: %g\n", d_med, d_iqr))
ens_pass <- (d_med == 0 && d_iqr == 0)
cat("  ENSEMBLE:", if (ens_pass) "PASS (bit-for-bit)" else "FAIL", "\n")

unlink(tmp, recursive = TRUE)
cat("\n=============================================================\n")
if (stitch_pass && ens_pass) {
  cat("PARITY PASS — stitch + ensemble reproduce research bit-for-bit.\n")
} else {
  cat("PARITY FAIL — see above.\n"); quit(status = 1)
}
