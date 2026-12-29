# Reproducing the results

Run every command from the repository root. Code names such as E3, B2 and G4 are explained in the
[glossary](METHODS_NOTES.md#1-glossary). Times are for a Windows laptop with an 8 GB GPU (RTX 4060).

**Contents:** [What you need](#what-you-need-for-what) · [0 Install](#0-install) · [1 Prepare the data](#1-prepare-the-data) ·
[2 Original models](#2-test-the-six-original-models) · [3 Confounding](#3-confounding-and-reliance-e1e6) · [4 Heat-maps](#4-heat-maps) ·
[5 Main experiment](#5-main-experiment-pre-registered) · [6 Follow-up](#6-follow-up-analyses-post-hoc) · [7 Report](#7-tables-figures-and-documents)

## What you need for what

| You have | You can run |
|---|---|
| Only this repository | `r5_primary_endpoint.py`, `e6_stratified_performance.py`, `e8_error_concordance.py`, `e10_shared_failures.py`, `e13_per100.py`, `e14_pilot_tables.py`, `e15_own_hospital_standard_views.py`, `make_figures.py`, `render_results.py`. Checked on a fresh copy without a GPU on 2026-12-30: all JSON files and tables came out identical |
| Also the images | Section 1, E1 and E2 (E2 also compares with a tracked prediction file) |
| Also a GPU | Training (E4, section 5, E9) and everything that uses the resulting weights |
| Also the six original weights | Sections 2 and 4, E3, E5 and E12 |

**The trained weights are not published.** The six original models can be retrained from `configs/*.yaml` with
`python -m src.train.train --config configs/convnext_tiny.yaml --out-dir runs/my_run`, but a new run does not give identical weights.
`checkpoints/FROZEN.md` lists the hashes of the originals.

**Good to know**
- Prediction, probe and training steps skip outputs that already exist. Scoring steps overwrite their JSON files and tables.
- Run one GPU job at a time on Windows: each process that loads PyTorch reserves about 2 GB of memory.
- If you hide the GPU, use `CUDA_VISIBLE_DEVICES=-1`. An empty value makes PyTorch report a GPU that it cannot open.

## 0. Install

```bash
python -m pip install -r requirements.txt         # CPU: tools, tests, scoring from tracked predictions
python -m pip install -r requirements-lock.txt    # or: exact versions with CUDA 12.8, for training and prediction
python -m pytest
```

## 1. Prepare the data

Download the datasets and place them as shown in the [data cards](DATA_CARDS.md#where-to-put-the-files). Then, on the CPU, in this order:

| step | command | output |
|---|---|---|
| External test lists | `python scripts/build_external_manifests.py` | `data/processed/external/`, `results/tables/R1_external_counts.md` |
| Expert landmarks | `python scripts/link_fp_landmarks.py` | `data/processed/landmarks/` |
| Scan areas, first pass | `python scripts/build_acquisition_metadata.py --no-consensus` (about 20 min) | `data/processed/masks/`, `metadata/` |
| Machine-specific scan areas | `python scripts/build_sector_consensus.py` | `data/processed/masks/consensus/` |
| Scan areas, final pass | `python scripts/build_acquisition_metadata.py` (about 20 min) | `data/processed/masks/`, `metadata/` |
| Near-duplicate images | `python scripts/find_caliper_pairs.py` (about 12 min) | `results/json/R1_caliper_pairs.json` |
| Gate G1 | `python scripts/research/g1_report.py` | `GATE_G1.md`, `results/json/G1.json` |

G1 uses the image-audit labels in `data/processed/audit/`, which are in the repository. A vision model rated them, not a person;
`scripts/audit_sheets.py` rebuilds the contact sheets if you want to rate them yourself.

**Already done, do not repeat for the study.**
- The splits in `data/splits/` are frozen. `python scripts/build_manifest.py` and then
  `python scripts/patient_split.py --out-dir runs/_split_check` rebuild them elsewhere for comparison; the result is identical.
- `python -m src.data.class_weights` made `data/processed/class_weights.json`.
- `results/json/R1_exact_duplicates.json` has no script of its own. It groups the training-hospital images by the `md5` column of
  `data/processed/metadata/acquisition_metadata.parquet`.

## 2. Test the six original models

```bash
python scripts/research/r2_reevaluate_existing.py      # GPU, about 30 min; writes results/preds/legacy_* and GATE_G2.md
```

## 3. Confounding and reliance (E1–E6)

| experiment | command | time |
|---|---|---|
| E1, E2, E6 | `python scripts/research/e1_confounding_tables.py`, then `e2_metadata_only_model.py` and `e6_stratified_performance.py` | minutes, CPU |
| E3 | `python scripts/research/e3_feature_probes.py --extract --probe --score --jobs 6` | about 40 min |
| E5 | `python scripts/research/e5_reliance_perturbation.py --predict --score` | about 1.5 h, GPU |
| E4 | `python scripts/research/build_cache.py --mode nonanat_only overlay_only sector_shape_only`, then `python scripts/research/e4_availability_train.py --train --evaluate` | about 2 h, GPU |

Set `OMP_NUM_THREADS=1` for the probes in E3, section 5 and E9.

## 4. Heat-maps

| step | command | time |
|---|---|---|
| Development, validation images only | `python scripts/research/r4_localisation.py --dev` | about 10 min, GPU |
| Gate G3; needs a clean, committed `src/` | `python scripts/research/r4_sanity_randomisation.py` | about 50 min, GPU |
| Final run | `python scripts/research/r4_localisation.py --run` | about 75 min, GPU |
| Summary | `python scripts/research/r4_summarise.py` | about 1 min, CPU |
| Link with correct answers | `python scripts/research/r4_association.py` | about 13 min, CPU |

## 5. Main experiment (pre-registered)

The training script refuses to start without the OSF link and commit in [GATE_G4.md](GATE_G4.md). Both are there.

| step | command | time |
|---|---|---|
| Cleaned images | `python scripts/research/build_cache.py --mode sector_letterbox sector_letterbox_inpaint` | about 5 min, CPU |
| 24 runs and one sensitivity run | `python scripts/research/r5_run_matrix.py` | about 11 h, GPU |
| Predictions and secondary analyses | `python scripts/research/r5_evaluate_matrix.py --predict --saliency --probes --score` | several hours, GPU |
| **Main result** | `python scripts/research/r5_primary_endpoint.py` (pre-registered; never edited) | 1 min, CPU |
| FetalCLIP probe | `python scripts/research/r5_fm_linear_probe.py --extract --probe --score` | GPU for `--extract` |

`r5_run_matrix.py --smoke` trains each arm for one epoch as a trial.

**FetalCLIP probe.** Install the package with `python -m pip install open_clip_torch==3.3.0 "timm==1.0.28"`; naming timm stops pip from
upgrading it. Put `FetalCLIP_config.json` (from github.com/BioMedIA-MBZUAI/FetalCLIP) and `FetalCLIP_weights.pt` (1.7 GB, from
huggingface.co/numansaeed/fetalclip-model) into `data/external_models/fetalclip/`. SHA-256 of the weights used:
`90916caa408baf9374ee3f8c1533463331a4ace37a13e61385e782905b35c310`.

## 6. Follow-up analyses (post hoc)

| experiment | command | time |
|---|---|---|
| E8, shared errors | `python scripts/research/e8_error_concordance.py` | 1 min, CPU |
| E9, which part helps | `python scripts/research/e9_run_ablation.py`, then `python scripts/research/e9_ablation.py --probes` | about 6 h GPU, then CPU |
| E10, shared failures after cleaning | `python scripts/research/e10_shared_failures.py` | 2 min, CPU |
| E12, calipers | `python scripts/research/e12_caliper_stress.py --predict --score` | about 1 h, GPU |
| E13, results per 100 scans | `python scripts/research/e13_per100.py` | 4 min, CPU |
| E14, pilot sample sizes | `python scripts/research/e14_pilot_tables.py` | seconds |
| E15, own hospital, standard views only | `python scripts/research/e15_own_hospital_standard_views.py` | seconds |

## 7. Tables, figures and documents

| step | command |
|---|---|
| Study figures 3, 7 and 8, and the figure list | `python scripts/research/make_figures.py` |
| "What the AI sees" figure; needs the African images | `python scripts/research/make_clinical_figures.py` |
| [RESULTS.md](RESULTS.md) | `python scripts/research/render_results.py` (stops if a number is missing) |
| [KEY_FINDINGS.md](KEY_FINDINGS.md) | `python scripts/research/render_results.py --template docs/research/templates/KEY_FINDINGS.template.md --out docs/research/KEY_FINDINGS.md` |
| Check that every results file is used | `python scripts/research/check_orphan_json.py` |

The experiment scripts draw the other figures. [STUDY_FIGURES.md](../../results/figures/STUDY_FIGURES.md) says which script made which file.
Figures are tracked as PDF; the PNG copies are not.
