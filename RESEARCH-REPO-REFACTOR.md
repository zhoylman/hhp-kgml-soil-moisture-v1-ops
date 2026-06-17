# Refactoring the research repo to match the ops repo

> Audience: a session (or person) reworking the **research** repo
> `hhp-kgml-soil-moisture-v1` to be as clean and tight as this ops repo
> (`hhp-kgml-soil-moisture-v1-ops`). The ops build forced us to understand the
> research code precisely; this doc captures what we learned, how the two relate,
> and a concrete, ordered refactor plan.

---

## 1. How the two repos relate

The ops repo is a **clean re-expression of the research inference path**, with
the model/forcing/stitch/ensemble/anomaly logic preserved bit-for-bit but the
*structure* rewritten: env-var paths, a shared smoothing module, accurate names,
dead code removed, frozen artifacts, and tests. Mapping:

| Research file | Ops equivalent | Notes |
|---|---|---|
| `R/5_1-compute-historical-forcing.R` | `R/2_2-compute-normalized-forcing.R` | Same 61-band build + min-max; env paths; reads pre-aligned static stack from the drop; `--from/--to`. |
| `R/5_2-…-run-uNET.R` (inference section) | `R/3_1-run-kfold-inference.R` | Same window/stack/inference/center-60; env paths; explicit `--use_state_dict --model_class TemporalUNet`. |
| `R/5_2-…-run-uNET.R` (stitch + ensemble) | `R/3_2-stitch-and-ensemble.R` + `R/sm_smoothing_utils.R` | **Math extracted to a shared module**, unit-tested, parity-proven. Added a `--from` gate for incremental stitching. |
| `R/X_X-compute-anomaly-for-day-of-interest.R` | `R/3_3-finalize.R` | `beta_fit_smi` ported verbatim; climatology read from drop history + fresh ensemble; the giant ggplot/plot code dropped (delivery-side concern). |
| `py/raster_inference.py` | `py/raster_inference.py` | Copied verbatim; only the default `--model_class` + docstrings renamed to `TemporalUNet`. |
| `py/model_config.py` (live `uNet` class) | `py/model_config.py` (`TemporalUNet`) | Only the ONE live class kept; all dead `'''…'''` `BiLSTM`/`uNet` duplicates removed; renamed accurately. |
| `py/define_hyperparams.py` | `py/define_hyperparams.py` | Trimmed to the 4 inference params (`num_classes, input_size, max_channels, dropout`); training/loss code dropped. |
| GridMET archive build (implicit) | `R/2_1-get-gridmet.R` | Standalone, env-driven; same `<var>_raw/ + gridmet_<var>.nc + _time.csv` layout. |
| (none) | `R/sm_ops_paths.R` | New: single resolver of all paths from env + depth. |
| (none) | `bin/build-ops-data-drop.sh`, `_build_manifest.py`, `verify-data-drop-manifest.py` | New: portable, checksummed data drop. |
| (none) | `bin/run-daily-ops.sh` | New: cron entry with the clear-stale step. |
| (none) | `tests/` | New: smoothing unit test + bit-for-bit parity test. |

---

## 2. What's cleaner in ops (the target qualities)

1. **One source of truth for the smoothing math** (`R/sm_smoothing_utils.R`):
   `gaussian_weights`, `blend_two`, `extract_center60`, `stitch_fold`,
   `ensemble_one_day`, and the params (`keep_len=60, stride=30, sigma=12`). Unit
   tested; the edge weight is **0.048718** (the research comment's "≈0.06" /
   "overlap=150" notes were wrong/inconsistent).
2. **Accurate names.** `TemporalUNet`, `3_1-run-kfold-inference`, etc. No
   `lstm`/`BiLSTM`/`uNET` misnomers.
3. **No dead code.** `model_config.py` had 4 dead class blocks inside a `'''…'''`
   string; only `uNet` was live.
4. **Env-var paths** via `R/sm_ops_paths.R` — no hardcoded `/data/ssd{2,3,4}`.
5. **Frozen artifacts in the drop:** `config/band-order.json` (the 61 channel
   order, generated from a real forcing tif and asserted == 61),
   `config/smoothing-params.json`.
6. **Resume-skip safety:** `run-daily-ops.sh` clears all stale intermediates for
   the refreshed period (the research code's `file.exists` skips silently reuse
   stale outputs after a GridMET refresh).
7. **Tests + parity:** deterministic stitch/ensemble proven bit-for-bit vs
   research over 16,230 dates.

---

## 3. Concrete refactor recommendations for the research repo

Ordered roughly by value / safety. None of these should change scientific
results — they're structural.

### 3.1 Kill the misleading names + dead code (high value, low risk)
- In `py/model_config.py`: delete the entire `'''…'''` block (lines ~86–407) —
  it's 4 dead `uNet`/`BiLSTM` class definitions. Rename the live `uNet` →
  `TemporalUNet`. (state_dict keys are layer attributes, not the class name, so
  existing weights still load.)
- Rename `py/*lstm*` and `R/5_2-…-run-uNET.R` to say what they do
  (`…temporal-cnn…` / `…run-kfold-inference…`). Add a header note: "temporal CNN,
  not an LSTM."
- In `py/define_hyperparams.py`: it never defines `input_size` (the inference
  path relies on the engine's fallback `61`). Define it explicitly.

### 3.2 Extract the shared smoothing module (high value)
- Move the stitch + ensemble math out of `R/5_2` into a sourced
  `R/sm_smoothing_utils.R` (copy this repo's). Have `5_2` `source()` it. This
  removes ~150 lines from `5_2` and makes the params a single definition.
- Add `tests/test_smoothing_utils.R` (copy ours) so the kernel/params are pinned.

### 3.3 Centralize + freeze the band order (high value — it's currently implicit)
- Generate `band-order.json` from `5_1`'s output (we do this in
  `bin/build-ops-data-drop.sh`) and have `5_1` assert the written stack has
  exactly those 61 names in that order. Today the order is implicit in the
  `dynamic_list` + `static_rast_ordered` + `circ` concatenation — easy to break.

### 3.4 Env-var the paths (medium value)
- Replace the hardcoded `/data/ssd2|ssd3|ssd4/...` in `5_1`, `5_2`, the anomaly
  script with a small `R/paths.R` resolver (copy `sm_ops_paths.R`'s pattern).
  Note the surprise we hit: shallow ensemble is on **ssd3**, middle on **ssd4** —
  a resolver that searches both avoids that footgun.

### 3.5 Fix the resume-skip correctness traps (medium/high value)
- `5_2`'s `latest_complete_end()` resumes after the **minimum** last-complete
  fold; a mid-fold crash leaves a permanently ragged ensemble (we observed the
  latest dates missing some folds). Replace with an **all-folds-complete** gate,
  and add an explicit "clear intermediates for refreshed dates" step (mirror
  `run-daily-ops.sh`). The four `file.exists` skips (180-stack, pred-180,
  center-60, ensemble dates_done) otherwise silently serve stale results.

### 3.6 Bound the stitch + ensemble to recent dates (HIGH value — multi-hour trap)
- `5_2`'s stitch RE-READS AND RE-BLENDS a fold's entire multi-year center-60
  history every run (~530 windows × 10 folds). In ops this stalled for **8+
  hours** on shallow alone before middle even started. The fix is NOT just
  gating writes — you must bound PROCESSING: filter the chunk list to
  `d_end >= since - keep_len` (keeps every chunk covering days ≥ since plus its
  blend neighbours). Output for days ≥ since is bit-identical to a full stitch;
  see `stitch_fold(since=)` + `tests/test_stitch_since.R`.
- `5_2`'s ensemble `dates_done` skip is **silently broken**:
  `sort(intersect(as.Date(...), as.Date(...)))` — `intersect()` strips the Date
  class to numeric, so `date %in% dates_done` never matches and every run
  re-iterates all ~16k dates. It only avoids actual recompute because
  `ensemble_one_day` has a per-day `file.exists` guard (so it's slow, not wrong).
  Fix: compare as character, or re-wrap `as.Date()`.

### 3.7 Parameterize the inference engine cleanly (low/medium)
- In `py/raster_inference.py`, `main()` builds `common_kwargs` WITHOUT
  `read_workers`/`prefetch_batches`/`pin_memory`, so those CLI flags are parsed
  but ignored (a latent perf bug — defaults used). Thread them through.
- Remove the **hardcoded GPU-name lookup** (`"NVIDIA RTX 2000E Ada Generation"`)
  in `py/10_1-lstm-inference-current.py` / `py/7_1-…`; take a device/env arg.
  Always export `CUDA_DEVICE_ORDER=PCI_BUS_ID` before `CUDA_VISIBLE_DEVICES`.

### 3.8 Consolidate the min-max CSVs (low)
- `min-max-definitions/` has `*-pretrain.csv`, `*-pretrain-shallow.csv`, and
  unsuffixed variants. The authoritative inference scalers are the **unsuffixed
  `*-pretrain.csv`** (depth-agnostic — `5_1` uses them for both depths). Delete
  or clearly archive the others; document which is canonical.

### 3.9 Document the depth semantics (low, but error-prone)
- shallow = 0–10 cm; middle = **10–50 cm** (the fine-tune target from
  `final-soil-moisture-data-generalized.csv`, `depth>10 & depth<=50`), even
  though the SPoRT *pretrain* target is 10–40 cm. Put this in the README so
  nobody "corrects" it. The "10-50cm" string currently only appears in a plot
  script (`X_check-results-updated.R`).

### 3.10 Bugs only visible by RUNNING it (found during the ops dress rehearsal)
These were not apparent from reading the code; they surfaced on a real run and
exist in the research repo too. Worth fixing there.
- **Date class silently lost through `for` / `intersect` / `match`.**
  `for (d in date_vec)` coerces `d` to a numeric epoch int; `intersect()` on two
  Date vectors does the same. This quietly breaks filename construction
  (`paste0("vwc_", d)` → `vwc_20364.tif`) and date membership filters wherever it
  occurs (the ensemble `dates_done` above is one instance). Iterate **by index**
  (`for (i in seq_along(x)) { d <- x[i] }`) or re-coerce `as.Date()` inside the
  loop. Grep the research R for `for (`…`in` over Date vectors.
- **`furrr` `.progress = TRUE` into a non-TTY log** writes a carriage-return
  progress bar that balloons into a single ~100 MB line in cron/file logs (we hit
  this in `5_2`'s ensemble). Gate it on `interactive()` or drop it for unattended
  runs.
- **NVML / `expandable_segments`.** On a host with a driver/userspace version
  mismatch, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (hardcoded in
  `5_2`) hard-crashes the CUDA allocator on the first large allocation. Don't set
  it unless the driver is known-good; the default allocator is fine. (Also: the
  big per-tile reshape needs ~11.5 GB for tile 512 — fine on 48 GB, OOMs a 16 GB
  card unless you shrink `seq_chunk_px`/`tile`.)

---

## 4. Suggested research-repo target layout (mirror ops)

```
R/
  1_x  bootstrap (SPoRT, statics, scalers)        # keep, but env-var paths
  2_x  forcing build  (= current 5_1)             # split download vs build like ops 2_1/2_2
  3_x  inference / stitch / ensemble / anomaly    # = current 5_2 + anomaly, using shared module
  sm_smoothing_utils.R                            # shared, sourced by both research + ops
  paths.R
py/
  raster_inference.py  model_config.py (TemporalUNet)  define_hyperparams.py
tests/
  test_smoothing_utils.R   test_parity_*.R
README.md   environment.yml
```
Keep the training code (`4_x`, the `5_X-unet-*` experiments) in a clearly-marked
`training/` area so the inference path is unambiguous.

---

## 5. Migration order (safe path)

1. Branch the research repo (you do git; this/ops repo never does).
2. `model_config.py` cleanup (3.1) — verify weights still load (`strict=True`).
3. Drop in `sm_smoothing_utils.R` + unit test (3.2); have `5_2` source it; run a
   stitch parity diff against existing outputs.
4. Freeze band order (3.3) + assert.
5. Env-var paths (3.4) + the all-folds gate / clear-stale (3.5).
6. Incremental stitch (3.6), engine kwargs + device (3.7).
7. CSV + docs (3.8, 3.9).

After each step, the bit-for-bit parity test (`tests/test_parity_stitch_ensemble.R`,
pointed at the research outputs) should stay green.
