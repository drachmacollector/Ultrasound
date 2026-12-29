# Methods notes

Definitions, data facts and pre-set rules behind the results. This file replaces the internal phase plans and progress reports.
The originals are unchanged at commit `7a5017a`:
[plans](https://github.com/drachmacollector/Ultrasound/tree/7a5017ac986ef2d440bda3026823a4e282f9b36f/docs/research/plans),
[progress reports](https://github.com/drachmacollector/Ultrasound/tree/7a5017ac986ef2d440bda3026823a4e282f9b36f/docs/research/walkthroughs),
[implementation plan](https://github.com/drachmacollector/Ultrasound/blob/7a5017ac986ef2d440bda3026823a4e282f9b36f/docs/research/02_IMPLEMENTATION_PLAN.md).

**Contents:** [1 Glossary](#1-glossary) · [2 Data facts](#2-data-facts) · [3 Scoring and statistics](#3-scoring-and-statistics) ·
[4 Rules set in advance](#4-rules-set-in-advance) · [5 Post-hoc plans](#5-post-hoc-plans) · [6 Details worth knowing](#6-details-worth-knowing)

## 1. Glossary

### Phases, gates and experiments

The research log and code comments use phase numbers. A gate is a check that had to pass before the next phase began.

| Phase | Content | Gate |
|---|---|---|
| R0 | Demo archived, repository rebuilt for the study | |
| R1 | Data tables, sector and overlay detection, image audit | [G1](GATE_G1.md): are the detectors good enough? |
| R2 | Evaluation code, six existing models re-tested | [G2](GATE_G2.md): are the old figures reproduced? |
| R3 | Confounding and reliance (E1–E6) | |
| R4 | Heat-maps against expert landmarks (E7) | [G3](GATE_G3.md): do the heat-maps depend on the trained weights? |
| R5 | New training runs, pre-registered | [G4](GATE_G4.md): registered on OSF before training? |
| R6 | Results tables, figures, literature search | |
| R7 | Follow-up after the main result (E9–E11), post hoc | |
| R8 | Results for clinicians (E12–E15), post hoc | |

| Experiment | Question |
|---|---|
| E1 | How strongly are machine and label linked in the training data? |
| E2 | Can the label be predicted without looking at the image? |
| E3 | Can the machine be read from a model's features? |
| E4 | Can a model learn the label when the anatomy is blanked out? |
| E5 | Do answers change when everything outside the scan area is removed? |
| E6 | How does performance differ between machines? |
| E7 | How much heat-map energy falls outside the scan area? (reported with R4) |
| E8 | Do different models fail on the same images? |
| E9 | Which part of the training recipe helps or hurts? |
| E10 | Does cleaning reduce the failures that models share? |
| E11 | The image-cleaning tool ([Input cleaning](INPUT_CLEANING.md)) |
| E12 | What do measurement calipers change? |
| E13 | Results per 100 scans |
| E14 | How many scans does a hospital's silent pilot need? |
| E15 | Own-hospital results on standard views only |

The research questions RQ1–RQ4 and predictions P1a–P4c are in the [proposal, section 3.4](01_RESEARCH_PROPOSAL.md).

### Training arms and run names

| Arm | Input | Training |
|---|---|---|
| `legacy` | whole frame, resized | the six original models, seed 42 |
| `b0` | whole frame, resized | baseline |
| `b1` | cropped to the scan area, shape kept | as `b0` |
| `b2` | as `b1`, detected calipers painted out | as `b0`, plus synthetic calipers on 30% of images |
| `b2smp` | as `b2` | plus machine-balanced sampling, no class weights |
| `b2sty` | as `b2` | plus style augmentation |
| `afp` | as `b2` | plus both ("anatomy-focused training protocol") |
| `afp_cw` | as `b2` | `afp` with class weights, one run (sensitivity check) |

A run is `<arm>_<model>_s<seed>`, for example `b2_convnext_s11`. New runs use seeds 11, 22 and 33. Model names:
`convnext` = ConvNeXt-Tiny, `effv2s` = EfficientNetV2-S, `efflite0` = EfficientNet-Lite0, `mnv3l` = MobileNetV3-Large,
`repvgga1` and `repvgga2` = RepVGG-A1 and A2.

### Terms

- **FPDB**: FETAL_PLANES_DB, the training dataset. **E6**, **S10**: GE Voluson machines in it (E6 also names an experiment).
- **Sector**: the scan area, usually fan-shaped. **UI**: text, rulers and panels drawn around it. **Calipers**: measurement crosses drawn on the scan.
- **Rejection**: a standard view answered as "Other". **Confusion**: a standard view answered as a different one.
- **EPG − area**: the share of heat-map energy on the annotated anatomy, minus the share of the image that the anatomy covers. Zero is no better than an even map.
- **Balanced accuracy**: the mean, over classes, of the share answered correctly.
- **Machine decodability**: how well a simple linear model names the machine from a classifier's internal features.

## 2. Data facts

Measured on 2026-11-12 from the downloaded files. Tests or scripts check the ones that the analysis relies on.

### 2.1 FETAL_PLANES_DB

- Our test set is the dataset's official one (`Train == 0`). We split the official training pool into training and validation by patient.
- "Other" by machine: 65.1% of Aloka and 13.6% of Voluson E6 images in training and validation. In the test set, 52.0% of Aloka,
  8.8% of E6 and 51.6% of S10 images. Only 11 S10 images are in training and validation.
- Image size nearly identifies the machine. The most common sizes are 640×392 (Aloka), 959×661 (E6) and 1137×787 (S10 and the
  rest); see [E1](../../results/tables/E1.md). Resizing every frame to a square therefore stretches each machine's images differently.
- Operators 1 and 2 used only the E6, operator 3 only the Aloka.
- 863 images are byte-identical copies in 384 groups, always within one patient and split. Eight groups in the test set carry
  contradictory labels, so any model must make at least 8 errors there.
- `PlaneN` in a file name is an acquisition number, not a view.

### 2.2 Landmark benchmark: FP, HC18 and UCL

- All 3,090 images of the FP subset are pixel-identical to FETAL_PLANES_DB images. They serve only as heat-map ground truth:
  validation images (238) for development, test images (1,486) for reporting. The benchmark's own `Split` column is ignored.
- Head landmarks exist only for the trans-thalamic plane.
- For the abdomen, neither diameter is always the longer one, so the longer is taken as the major axis of the ellipse.
- The subject columns of HC18 and UCL are empty. Patient IDs come from the number at the start of the file name: 806 for HC18,
  as documented, and 51 for UCL. A UCL number that appears under several anatomies is treated as one patient, which can only widen the intervals.
- Select annotation columns by name: their order differs between files, and femur files use `Patient` instead of `SubjectID`.

### 2.3 African fetal planes

- Patient numbers repeat between countries, so IDs include the country: 127 patients. Malawi has 27 IDs instead of 25, because two IDs have a single image.
- Ghana and Uganda have no thorax images.
- The authors cropped the images to the scan area and removed logos and controls. Part of any drop on this set may therefore come
  from different framing, not different anatomy.
- We use all 450 images as a test set and ignore the authors' `Train` column.

### 2.4 Identifiers

- `image_id` is the file name for FETAL_PLANES_DB, and `hc18/<name>`, `ucl/<anatomy>/<name>` or `african/<name>` otherwise.
- `patient_id` always names the dataset: `fpdb_<n>`, `hc18_<n>`, `ucl_<n>`, `afr_<ISO3>_<n>`.

## 3. Scoring and statistics

- **Classes.** Models choose among 8 classes. The external sets label only the body part, so the three brain planes are merged into
  "Head". `pred_full` is the merged version of the top answer and is the main scoring rule.
- **Restricted scoring** (`pred_restricted`) lets a model choose only among views that the dataset contains. It shows whether an
  error is a refusal or a real confusion.
- **Intervals.** 95% patient-clustered bootstrap, 2,000 resamples, seed 20261109. Comparisons resample the same patients for both
  models, and multi-seed results use one draw for all seeds.
- **Macro-F1** leaves out a class only when it has no true or predicted image in a resample.
- **Balanced accuracy on the pooled external sets** gives thorax a quarter of the weight, although it has only 75 images. Expect wide
  intervals. On HC18, which has head images only, it is simply head recall.

## 4. Rules set in advance

These were written before the analysis they govern. The rules for R5 are in the [pre-registration](PREREGISTRATION.md), which is the binding text.

**Gate G1 (image audit).** Audit sample: 150 training and 150 test images, stratified by machine and view.
- Calipers become the main topic only if they are at least 10 points more common on standard views. *They were not.*
- The caliper detector needs a recall of 0.80 on the training audit after at most one retune. *It reached 0.20, so experiment
  E5a, which removes calipers, was dropped.*
- At least 20 image pairs with and without calipers, or the paired test (E5d) is dropped. *There were none.*
- Scan-area outlines right on 90% of images for every machine, or a machine-specific prior from training images is added and re-checked. *Added; it then passed.*
- Landmarks right on at least 14 of 15 images. *15 of 15.*

**Gate G2 (reproduction).** ConvNeXt-Tiny macro-F1 within 0.005 of the demo's 0.8927, and accuracy on HC18 and UCL within 0.3 points of 83.6%.

**E2.** Model settings fixed beforehand, with no tuning on the test set.

**E3.** The machine is also decoded within one true view at a time, because view and machine are linked.

**E4.** Training as in the baseline. "Above chance and above the machine-only model" counts as evidence that non-anatomical content carries the label.

**E5.** Reliance on content outside the scan area is claimed only if three ways of blanking it (zero, median, blur) agree in direction and size.

**Gate G3 (heat-map sanity).** After re-initialising the head and the last stage, the median SSIM and the median rank correlation
with the original map must both fall below 0.5. Methods that fail are excluded.

**R4.** The code was developed on validation images only and frozen at commit `512cede` before any test heat-map. A loader fix that
does not change the maps followed in `2e9c2c2`. The link between heat-maps and correct answers was exploratory for the six original
models and confirmatory for the R5 models.

## 5. Post-hoc plans

These analyses were planned **after** the pre-registered result was known. Their plans were still committed before the runs.

### 5.1 R7: which part helps? (commit `416af4b`, 2026-11-14 12:48)

**Why.** The full recipe beat the baseline for one model only, while image cleaning alone gave the largest gain on both and also
helped a frozen foundation model.

- **E9.** Two new arms, `b2smp` and `b2sty`, two models, three seeds: 12 runs with the R5 settings.
  - Endpoint: that of R5, pooled external balanced accuracy.
  - Contrasts per model: `b2smp` − `b2`, `b2sty` − `b2` and `afp` − `b2`, with Holm correction over the six tests.
  - Cleaning gain split into `b1` − `b0` and `b2` − `b1`.
  - Also reported per arm: rejection rate, machine decodability and own-hospital macro-F1. There is no pass or fail.
- **E10.** The share of external images that both models get wrong, per arm; `b2` − `b0` is the paired contrast. Seed 11 is primary.
- **E11.** Package the cleaning step as a tool that gives exactly the input used by `b2`.
- **Added later:** the split by detected calipers in E9 was added after the R5 results but before any E9 result. The E9 code was also
  run on partial seeds for progress updates; nothing was tuned.

### 5.2 R8: results for clinicians (commit `cf7ffdf`, 2026-11-14 19:38)

The plan listed six outputs, which the code calls O1 to O6:

| Output | Content |
|---|---|
| O1 | Results per 100 scans (E13): correct, declined, wrong anatomy |
| O2 | Caliper test (E12): draw calipers on clean scans, remove them from marked scans |
| O3 | Silent-pilot tools for a hospital: sample sizes (E14), [scoring sheet](pilot/silent_pilot_scoring_sheet.csv), `scripts/pilot_summary.py` |
| O4 | Checklist for physicians (in the article) |
| O5 | Picture of what the software sees, before and after cleaning |
| O6 | The article |

E8 (November 2026, after registration) and E15 (December 2026) were single post-hoc additions, recorded in the [research log](RESEARCH_LOG.md).

## 6. Details worth knowing

**Finding the scan area.** The threshold is the background brightness, not Otsu's method, which cut away dark fluid. The
machine-specific prior is built from training images and applied only to FETAL_PLANES_DB. Outlines were not audited on the external
sets; spot checks found small inset pictures inside some UCL scan areas. Shapes found:

| Dataset | Fan | Linear | Full frame |
|---|---|---|---|
| FETAL_PLANES_DB | 5,645 | 4,682 | 2,073 |
| HC18 | 666 | 313 | 20 |
| UCL | 227 | 86 | 111 |
| African | 361 | 53 | 36 |

**Finding calipers.** The detector looks for thin crosses. It misses faint, dotted and thick (2-pixel) ones, so any caliper count is a
lower limit. It finds one or more on 28% of UCL and 97% of Ghana images. Its settings are in
`data/processed/audit/overlay_params.json`.

**Femur heat-maps.** The femur covers about 3% of the image and one Grad-CAM cell about 2%. Its low score under Grad-CAM is therefore
mostly a matter of resolution, and it reverses with the finer occlusion method.

**Heat-map scores that use the predicted view** (`epg_pred`) look like a very good error detector only because they still use the true
anatomy's outline. They are not evidence. The version usable without annotations is the share of energy outside the scan area (`out_sector_frac_pred`).

**Sampler.** Machine groups with fewer than 30 images are merged, and the balance check pools the first two epochs. Both choices are in the pre-registration.

**Training record.** The 25 R5 runs started at commit `7f61029`, right after the OSF link was added. The matrix was paused once
between runs, which changes nothing because each run starts from its own seed. No run diverged or was repeated. In E9,
`b2smp_effv2s_s11` peaked at epoch 2 and stopped at epoch 10; it is valid under the rules and was kept.

**Code changes after the runs.** Prediction files store the commit they were made from. R2 files say `8f6ba09a68-dirty` because that
code was committed just after the run.

**Machine limits.** On Windows, each process that loads PyTorch reserves about 2 GB of memory, so run one GPU job at a time. Use
`OMP_NUM_THREADS=1` for the parallel probe fits, which are otherwise 10 to 25 times slower.
