#!/usr/bin/env Rscript
# Unit tests for R/sm_smoothing_utils.R — the verbatim-reuse smoothing module.
# Asserts the Gaussian kernel, parameters, and center-60 date mapping match the
# research pipeline exactly. Run: Rscript tests/test_smoothing_utils.R

repo <- normalizePath(file.path(dirname(sub("^--file=", "",
          grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE))), ".."))
suppressPackageStartupMessages(source(file.path(repo, "R", "sm_smoothing_utils.R")))

ok <- 0L
check <- function(cond, msg) {
  if (!isTRUE(cond)) stop("FAIL: ", msg, call. = FALSE)
  ok <<- ok + 1L
  cat("  ok -", msg, "\n")
}

# --- parameters ---
p <- sm_smooth_params()
check(p$keep_len == 60L,            "keep_len == 60")
check(p$stride_days == 30L,         "stride_days == 30")
check(p$sigma_days == 12,           "sigma_days == 12")
check(p$overlap == 30L,             "overlap == keep_len - stride == 30")
check(identical(p$center_idx, 61:120), "center_idx == 61:120")
check(p$timesteps == 180L,          "timesteps == 180")

# --- gaussian kernel ---
w <- gaussian_weights()
check(length(w) == 60L,                          "gaussian_weights length == 60")
check(abs(w[1]  - 0.048718) < 1e-5,              "edge weight w[1] ~= 0.048718")
check(abs(w[60] - 0.048718) < 1e-5,              "edge weight w[60] ~= 0.048718")
check(isTRUE(all.equal(w[1], w[60])),            "kernel symmetric at edges")
check(isTRUE(all.equal(w, rev(w))),              "kernel symmetric overall")
check(abs(w[30] - 0.999132) < 1e-5,              "peak weight w[30] ~= 0.999132")
check(abs(w[31] - 0.999132) < 1e-5,              "peak weight w[31] ~= 0.999132")
check(which.max(w) %in% c(30L, 31L),             "kernel peaks at center day 30/31")

# --- center-60 date mapping ---
d_end <- as.Date("2020-06-30")
dc <- dates_for_center60(d_end)
check(length(dc) == 60L,                         "dates_for_center60 length == 60")
check(dc[1]  == d_end - 119,                     "center60 starts at d_end - 119")
check(dc[60] == d_end - 60,                      "center60 ends at d_end - 60")
full <- seq(d_end - 179, d_end, by = "1 day")
check(isTRUE(all(dc == full[61:120])),           "center60 dates == 180-window bands 61:120")

cat(sprintf("\nALL %d ASSERTIONS PASSED\n", ok))
