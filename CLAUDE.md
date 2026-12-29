# CLAUDE.md

Instructions for AI coding agents working in this repository.

## Project (research study, not a product)
"Anatomy or Acquisition?" audits shortcut reliance and anatomical grounding of fetal standard-plane classifiers
trained on FETAL_PLANES_DB, with external validation on HC18, UCL and African images. Public data only.
Before changing anything, read `docs/research/METHODS_NOTES.md` (definitions, data facts, pre-set rules) and
`docs/research/REPRODUCE.md` (every command). The old real-time demo is described in `docs/HISTORY.md`; its code is only
at commit `b854a34`. Do not bring it back or import it.

## Hard rules
- Never tune, select or early-stop on test or external sets. Validation = `data/splits/val.csv` only.
  `src/train/train.py::assert_no_leakage` enforces the path and patient-disjointness checks.
- `data/splits/{train,val,test}.csv` are frozen (`tests/test_splits_frozen.py`). Never regenerate them.
- `checkpoints/` is frozen (six legacy seed-42 models; see `checkpoints/FROZEN.md`). Never write there.
  New training goes to `runs/<run_id>/` via `--out-dir`.
- Never edit `docs/research/PREREGISTRATION.md` or `scripts/research/r5_primary_endpoint.py`. Keep the `OSF:` and
  `PREREGISTRATION commit:` lines in `GATE_G4.md`, which `r5_run_matrix.py` reads.
- Every evaluation writes per-image parquet to `results/preds/<run_id>/`. Tables and figures are built only
  from these (and the JSON derived from them).
- `RESULTS.md` and `KEY_FINDINGS.md` are generated: edit their templates or the research log, then re-render.
- Every number carries a 95% patient-clustered bootstrap CI (`src/eval/stats.py`; B=2000, seed 20261109).
  Comparisons use the paired cluster bootstrap.
- Config is always read from the checkpoint (`src/models/loading.py`). Train and eval preprocessing must
  match (`tests/test_transforms_parity.py`).
- The FP landmark subset is pixel-identical to FPDB images. Use it ONLY as localisation ground truth
  (val for development, test for reporting); never train on it. HC18/UCL/African are external test sets only.
- Patient IDs are dataset-qualified strings: `fpdb_<n>`, `hc18_<prefix>`, `ucl_<prefix>`, `afr_<ISO3>_<n>`.
- No clinical or regulatory claims anywhere. NatalIA is a phantom, never patient data.
- New metrics require unit tests with hand-computed answers. Log every task in `docs/research/RESEARCH_LOG.md`
  (run_id, git hash, outcome, deviations).
- The submitted article promises that these stay public: the analysis code, `results/preds`, `literature_search_log.md`,
  `review_evidence_table.csv`, the pilot scoring sheet, `scripts/pilot_summary.py` and `scripts/clean_ultrasound.py`.
- Commits: on `main`, plain-language messages, no attribution lines. Never push.
- This repository is public. Manuscript drafts, `submission/`, `scripts/manuscript/`, contact details and third-party papers
  are git-ignored and must never be tracked. Rules for them are in `CLAUDE.local.md` (local only).

## Environment
Python 3.11, torch 2.11+cu128, timm 1.0.28, albumentations 2.0.8. Windows; run everything from the repo root; use pathlib.
- Every process that imports torch reserves about 2 GB of virtual memory (WinError 1455 with about 12 or more at once), so do not
  overlap GPU jobs that each start DataLoader workers.
- CPU-parallel sklearn work must use `OMP_NUM_THREADS=1` and torch-free worker processes; multi-threaded BLAS made probe
  fits 10–25× slower.
- Every new input shape costs about 5 s of cuDNN set-up for fp32 forward and backward, so saliency code pads CAM batches to a fixed
  size (`SaliencyEngine.cam_batch`).
- Split CSVs contain backslash paths, so normalise on load. albumentations 2.0.x argument names (`gamma_limit`,
  `PadIfNeeded(fill=...)`) are pinned on purpose.

## Layout
src/data (datasets, transforms) · src/preprocess (sector, overlays, caliper_aug, pipeline, clean) ·
src/models (backbone, loading, gradcam/saliency, cam_localisation) · src/localisation (anatomy_masks, metrics, runner) ·
src/eval (predict, stats, metrics, scoring, external) · src/train (train.py, sampler) · src/audit ·
scripts/ (data preparation, tools) · scripts/research/ (one script per experiment) · configs/ and configs/research/ (arms) ·
results/ · runs/ (git-ignored) · docs/research/ · archive/docs/ (three demo reports quoted by Gate G2)
