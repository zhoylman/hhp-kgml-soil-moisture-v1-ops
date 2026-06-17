#!/usr/bin/env Rscript
# Diagnose "SW looks wettest-wet": is the current provisional value an outlier
# vs its own climatology, and is the PROVISIONAL pipeline biased vs the
# FINALIZED/historical pipeline (which would inflate SMI most in the low-variance SW)?
#   DEPTH_FLAG=shallow Rscript tests/diag_sw_smi.R
suppressPackageStartupMessages({ library(terra); library(stringr); library(glue) })
REPO <- normalizePath(file.path(dirname(sub("^--file=", "",
  grep("^--file=", commandArgs(FALSE), value = TRUE))), ".."))
source(file.path(REPO, "R", "sm_ops_paths.R"))
P <- sm_ops_paths()
cat("Depth:", P$depth_flag, "\n")

# SW box (AZ/NM): lon -115..-103, lat 31..37
sw <- ext(-115, -103, 31, 37)
stats <- function(r, lab) {
  v <- values(crop(r, sw)); v <- v[is.finite(v)]
  cat(sprintf("  %-26s n=%d  mean=%.4f  sd=%.4f  min=%.4f  max=%.4f\n",
              lab, length(v), mean(v), sd(v), min(v), max(v)))
  invisible(v)
}
find_vwc <- function(d) {
  fn <- paste0("vwc_", as.character(d), ".tif")
  for (dir in c(P$ensemble_median_dir, P$history_median_dir, P$prov_median_dir))
    if (file.exists(file.path(dir, fn))) return(file.path(dir, fn))
  NA_character_
}

cat("\n== current provisional SMI (1d latest) over SW ==\n")
smi <- file.path(P$products_dir, "smi-1d-provisional", "smi_latest.tif")
if (file.exists(smi)) {
  r <- rast(smi); sv <- stats(r, "SMI 1d")
  cat(sprintf("  frac > +1 (very wet): %.1f%%   frac > +2: %.1f%%   frac < -1: %.1f%%\n",
              100*mean(sv > 1), 100*mean(sv > 2), 100*mean(sv < -1)))
} else cat("  (no provisional SMI 1d latest found)\n")

cat("\n== raw VWC magnitude (current provisional 2026-05-31) over SW ==\n")
cur <- find_vwc(as.Date("2026-05-31"))
if (!is.na(cur)) stats(rast(cur), "VWC provisional 05-31")

cat("\n== PROVISIONAL vs FINALIZED bias (continuity across the seam) ==\n")
# finalized edge ~2026-03-02 (history), provisional starts 2026-03-03 -> adjacent days
fin <- find_vwc(as.Date("2026-03-02")); prov <- find_vwc(as.Date("2026-03-03"))
cat("  2026-03-02 from:", ifelse(is.na(fin),"NA",dirname(fin)), "\n")
cat("  2026-03-03 from:", ifelse(is.na(prov),"NA",dirname(prov)), "\n")
if (!is.na(fin) && !is.na(prov)) {
  rf <- crop(rast(fin), sw); rp <- crop(rast(prov), sw)
  d  <- values(rp) - values(rf); d <- d[is.finite(d)]
  cat(sprintf("  SW mean(prov 03-03 - final 03-02) = %+.4f  (sd %.4f)  -- one day apart, should be ~0\n",
              mean(d), sd(d)))
}

cat("\n== is the current value an outlier vs its 1997-2025 climatology? (SW sample pixels) ==\n")
md <- "05-31"; yrs <- 1997:2025
clim_paths <- vapply(yrs, function(Y) find_vwc(as.Date(sprintf("%d-%s", Y, md))), character(1))
clim_paths <- clim_paths[!is.na(clim_paths)]
cat("  climatology years available for", md, ":", length(clim_paths), "\n")
if (length(clim_paths) >= 10 && !is.na(cur)) {
  clim <- rast(clim_paths)               # 29 layers
  curr <- rast(cur)
  set.seed(1)
  pts <- spatSample(crop(curr, sw), 6, "regular", na.rm = TRUE, xy = TRUE)[, c("x","y")]
  cm <- extract(crop(clim, sw), pts)[,-1]
  cv <- extract(crop(curr, sw), pts)[,-1]
  for (i in seq_len(nrow(pts))) {
    cc <- as.numeric(cm[i,]); cc <- cc[is.finite(cc)]
    if (!length(cc)) next
    pct <- mean(cc <= cv[i])
    cat(sprintf("  px(%.2f,%.2f): current=%.4f  clim[min %.4f, mean %.4f, max %.4f]  -> percentile %.1f%%\n",
                pts$x[i], pts$y[i], cv[i], min(cc), mean(cc), max(cc), 100*pct))
  }
}
