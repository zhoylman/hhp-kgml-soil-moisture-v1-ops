##############################################################
# sm_ops_paths.R
#
# Single place that resolves every ops path from environment variables +
# DEPTH_FLAG. Sourced by R/2_2, R/3_1, R/3_2, R/3_3 so the disk layout is
# defined once. Read-only inputs come from $HHP_OPS_DATA_ROOT (the data drop);
# writable outputs go under $INFER_OUT_ROOT, suffixed by depth.
##############################################################

sm_ops_paths <- function(depth_flag = Sys.getenv("DEPTH_FLAG", "shallow")) {
  stopifnot(depth_flag %in% c("shallow", "middle"))

  data_root <- Sys.getenv("HHP_OPS_DATA_ROOT")
  if (data_root == "") stop("HHP_OPS_DATA_ROOT is not set (see .env.example)")
  out_root <- Sys.getenv("INFER_OUT_ROOT")
  if (out_root == "") stop("INFER_OUT_ROOT is not set (see .env.example)")

  forcing_dir <- Sys.getenv("FORCING_NORM_DIR")
  if (forcing_dir == "") forcing_dir <- file.path(out_root, "historical-forcing-data-normalized")
  gridmet_dir <- Sys.getenv("GRIDMET_OUT_DIR")
  if (gridmet_dir == "") gridmet_dir <- file.path(out_root, "gridmet")

  ens_root <- file.path(out_root, paste0("ensemble-smoothed-daily-", depth_flag))

  list(
    depth_flag = depth_flag,
    data_root  = data_root,
    out_root   = out_root,

    # ---- read-only inputs (data drop) ----
    models_root        = file.path(data_root, "weights", depth_flag),
    minmax_seq         = file.path(data_root, "config", "min-max-definitions",
                                   "seq-min-max-definitions-pretrain.csv"),
    minmax_static      = file.path(data_root, "config", "min-max-definitions",
                                   "static-min-max-definitions-pretrain.csv"),
    band_order_json    = file.path(data_root, "config", "band-order.json"),
    smoothing_json     = file.path(data_root, "config", "smoothing-params.json"),
    static_rasters_dir = file.path(data_root, "static", "rasters"),
    static_stack_path  = file.path(data_root, "static", "static-data-stack",
                                   "static_aligned_stack.tif"),
    # historical VWC ensemble baseline for the SMI climatology (median/ + iqr/)
    history_median_dir = file.path(data_root, "inference-history", depth_flag, "median"),
    history_iqr_dir    = file.path(data_root, "inference-history", depth_flag, "iqr"),

    # ---- writable outputs (per depth) ----
    gridmet_dir   = gridmet_dir,
    forcing_dir   = forcing_dir,
    stack_dir     = file.path(out_root, paste0("inference-stack-temp-",       depth_flag)),
    pred_dir      = file.path(out_root, paste0("predictions-180-",            depth_flag)),
    center_dir    = file.path(out_root, paste0("predictions-center60-",       depth_flag)),
    smoothed_dir  = file.path(out_root, paste0("predictions-smoothed-daily-", depth_flag)),
    time_dir      = file.path(out_root, paste0("time-index-",                 depth_flag)),
    ensemble_root      = ens_root,
    ensemble_median_dir = file.path(ens_root, "median"),
    ensemble_iqr_dir    = file.path(ens_root, "iqr"),
    products_dir  = file.path(out_root, paste0("products-", depth_flag)),

    # ---- leading-edge / provisional (nowcast) ----
    # Single-window estimate for the most recent ~60-89 days that the stride-30
    # center-60 stitch can't reach yet. Recomputed each run; days graduate to the
    # final (non-provisional) folders above once a 30-grid window covers them.
    leading_pred_dir   = file.path(out_root, paste0("predictions-leading-180-", depth_flag)),
    leading_center_dir = file.path(out_root, paste0("predictions-leading-", depth_flag)),
    prov_median_dir    = file.path(out_root, paste0("ensemble-provisional-", depth_flag), "median"),
    prov_iqr_dir       = file.path(out_root, paste0("ensemble-provisional-", depth_flag), "iqr"),
    smi_prov_dir       = file.path(out_root, paste0("products-", depth_flag), "smi-provisional")
  )
}
