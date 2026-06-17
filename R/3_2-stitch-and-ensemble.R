##############################################################
# 3_2-stitch-and-ensemble.R
#
# Phase 3b: stitch each fold's center-60 chunks into a daily VWC series via the
# temporal-Gaussian cross-fade, then ensemble the folds into daily median + IQR.
#
# All math is imported VERBATIM from R/sm_smoothing_utils.R (the single source
# of truth, shared with the research pipeline): stitch_fold() and
# ensemble_one_day(). This script only wires paths (R/sm_ops_paths.R) and
# parallelism. Ported from research R/5_2 (stitch + ensemble sections).
#
# Usage:
#   DEPTH_FLAG=shallow Rscript R/3_2-stitch-and-ensemble.R
#   Rscript R/3_2-stitch-and-ensemble.R --depth middle --workers 32
##############################################################

suppressPackageStartupMessages({
  library(terra)
  library(tidyverse)
  library(glue)
  library(stringr)
  library(furrr)
  library(tictoc)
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
source(file.path(REPO, "R", "sm_smoothing_utils.R"))

terraOptions(memfrac = 0.7)

# ---- CLI -------------------------------------------------------------------
args <- commandArgs(trailingOnly = TRUE)
get_opt <- function(flag, default = NULL) {
  if (flag %in% args) {
    i <- which(args == flag); if (i + 1 > length(args)) stop(flag, " needs a value")
    return(args[i + 1])
  }
  default
}
depth_opt <- get_opt("--depth")
if (!is.null(depth_opt)) Sys.setenv(DEPTH_FLAG = depth_opt)
workers   <- as.integer(get_opt("--workers", "32"))
since_opt <- get_opt("--from")  # optional: only (re)write stitched/ensemble days >= this date
since     <- if (!is.null(since_opt)) as.Date(since_opt) else NULL
leading   <- ("--leading" %in% args)  # provisional ensemble from the leading window

P <- sm_ops_paths()
message("Depth: ", P$depth_flag, " | workers: ", workers)

# ---- leading (provisional) ensemble: single-window, no Gaussian stitch -----
if (leading) {
  lfolds <- list.dirs(P$leading_center_dir, recursive = FALSE, full.names = FALSE)
  lfolds <- lfolds[grepl("^fold_\\d+$", lfolds)]
  if (!length(lfolds)) stop("No leading outputs in ", P$leading_center_dir, " (run 3_1 --leading first)")
  lead_paths <- vapply(lfolds, function(f) {
    g <- list.files(file.path(P$leading_center_dir, f),
                    pattern = "^pred-leading-\\d{4}-\\d{2}-\\d{2}\\.tif$", full.names = TRUE)
    g[which.max(as.Date(str_extract(basename(g), "\\d{4}-\\d{2}-\\d{2}")))]
  }, character(1))
  F <- max(as.Date(str_extract(basename(lead_paths), "\\d{4}-\\d{2}-\\d{2}")))
  fin <- list.files(P$ensemble_median_dir, pattern = "^vwc_\\d{4}-\\d{2}-\\d{2}\\.tif$")
  finalized_edge <- if (length(fin)) max(as.Date(str_extract(fin, "\\d{4}-\\d{2}-\\d{2}"))) else (F - 120)
  if (finalized_edge < F - 119)
    message("WARN: finalized edge ", finalized_edge, " is >119d behind F=", F,
            " — run the grid 3_1/3_2 first or some days fall in neither folder.")
  message("Provisional: F=", F, " | finalized_edge=", finalized_edge, " | folds=", length(lfolds))
  written <- ensemble_provisional(lead_paths, F, finalized_edge, P$prov_median_dir, P$prov_iqr_dir, workers = workers)
  removed <- prune_graduated(c(P$prov_median_dir, P$prov_iqr_dir), finalized_edge)
  message("Provisional days written: ", length(written),
          if (length(written)) paste0(" (", min(written), " .. ", max(written), ")") else "",
          " | graduated & pruned: ", removed)
  quit(save = "no", status = 0)
}

# ---- discover folds from the center-60 outputs -----------------------------
fold_ids <- list.dirs(P$center_dir, recursive = FALSE, full.names = FALSE)
fold_ids <- fold_ids[grepl("^fold_\\d+$", fold_ids)]
if (length(fold_ids) == 0) stop("No fold_* dirs with center-60 outputs found in: ", P$center_dir)
message("Folds: ", paste(fold_ids, collapse = ", "))

center_dir_f   <- setNames(file.path(P$center_dir,   fold_ids), fold_ids)
smoothed_dir_f <- setNames(file.path(P$smoothed_dir, fold_ids), fold_ids)
invisible(lapply(c(smoothed_dir_f, P$ensemble_median_dir, P$ensemble_iqr_dir),
                 dir.create, recursive = TRUE, showWarnings = FALSE))

# ============================
# Stitch (Gaussian cross-fade) PER FOLD -> daily TIFFs
# ============================
w <- gaussian_weights()
tictoc::tic("Stitch per fold")
for (fold_id in fold_ids) {
  message("\n--- Stitching fold: ", fold_id, " ---")
  ok <- stitch_fold(center_dir_f[[fold_id]], smoothed_dir_f[[fold_id]], w = w, since = since)
  if (!isTRUE(ok)) message("  No center-60 files for ", fold_id, "; skipped.")
}
tictoc::toc()
message("\nAll folds stitched to daily rasters in: ", P$smoothed_dir)

# ============================
# ENSEMBLE: median + IQR across folds
# ============================
fold_files <- purrr::map_dfr(fold_ids, function(fid) {
  files <- list.files(smoothed_dir_f[[fid]],
                      pattern = "^vwc_\\d{4}-\\d{2}-\\d{2}\\.tif$", full.names = TRUE)
  if (!length(files)) return(NULL)
  tibble(fold = fid, path = files,
         date = as.Date(str_extract(basename(files), "\\d{4}-\\d{2}-\\d{2}")))
})
if (nrow(fold_files) == 0) {
  # Legitimate when `since` is past the stitchable range (no new grid windows yet):
  # nothing to ensemble. Exit cleanly so the daily proceeds to finalize/leading.
  message("No stitched daily files in range — nothing to ensemble. Done.")
  quit(save = "no", status = 0)
}

dates_all   <- sort(unique(fold_files$date))
# Dates already ensembled. NB: compare as CHARACTER — intersect() on two Date
# vectors silently coerces to numeric, so `date %in% dates_done` never matches
# and the whole history gets re-iterated every run. Strings compare correctly.
done_median <- str_extract(list.files(P$ensemble_median_dir, pattern = "^vwc_\\d{4}-\\d{2}-\\d{2}\\.tif$"), "\\d{4}-\\d{2}-\\d{2}")
done_iqr    <- str_extract(list.files(P$ensemble_iqr_dir,    pattern = "^vwc_\\d{4}-\\d{2}-\\d{2}\\.tif$"), "\\d{4}-\\d{2}-\\d{2}")
dates_done  <- intersect(done_median, done_iqr)   # character intersect

# When incremental (since set), only consider dates >= since — never touch history.
ff <- fold_files
if (!is.null(since)) ff <- ff[ff$date >= since, , drop = FALSE]
files_by_date <- ff |>
  filter(!(as.character(date) %in% dates_done)) |>
  group_by(date) |>
  summarise(paths = list(path), .groups = "drop")

message("Total dates: ", length(dates_all),
        " | already done: ", length(dates_done),
        " | remaining: ", nrow(files_by_date))

emed <- P$ensemble_median_dir; eiqr <- P$ensemble_iqr_dir
if (nrow(files_by_date) == 0) {
  message("Ensemble: nothing new to compute.")
} else {
  plan(multisession, workers = workers)
  tictoc::tic("Parallel ensemble")
  results <- furrr::future_map2(
    files_by_date$date, files_by_date$paths,
    ~ ensemble_one_day(.x, .y, emed, eiqr),
    .progress = interactive()   # NEVER TRUE in cron/file logs: the CR progress bar balloons to ~100MB
  )
  tictoc::toc()
  plan(sequential)
  message("Ensemble complete: ", sum(unlist(results)), " new daily rasters written.")
}
message("Median: ", emed, " | IQR: ", eiqr)

tf <- try(terra::tmpFiles(), silent = TRUE)
if (!inherits(tf, "try-error") && length(tf)) suppressWarnings(file.remove(tf))
gc()
message("\nDONE (depth_flag = ", P$depth_flag, ").")
