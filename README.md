# Anatomy or Acquisition?

**Do fetal ultrasound classifiers recognise the anatomy, or the machine that took the picture?**

This study audits deep-learning models that name the standard view in a fetal ultrasound image
(head, abdomen, femur, and so on). The models are trained on one public dataset from Barcelona, then
tested on images from the Netherlands, the UK and five African countries. The main experiment was
[pre-registered on OSF](https://osf.io/635sf/overview) before training.

> This is research code, not a medical device. It makes no clinical or regulatory claims.

**Start here:** [Key findings](docs/research/KEY_FINDINGS.md) · [All results](docs/research/RESULTS.md) ·
[Reproduce](docs/research/REPRODUCE.md) · [Data](docs/research/DATA_CARDS.md) ·
[Terms and methods notes](docs/research/METHODS_NOTES.md) · [Project history](docs/HISTORY.md)

## Main findings

1. **Performance drops at new hospitals, mostly through refusals.** Out of 100 scans of a standard view, a
   typically built model (ConvNeXt-Tiny) gave:

   | | correct | declined ("not a standard view") | wrong anatomy |
   |---|---|---|---|
   | Own hospital | 96 [96, 97] | 3 [3, 4] | 0.2 [0.1, 0.3] |
   | New hospitals | 82 [80, 84] | 17 [15, 20] | 1 [0, 1] |

2. **The scanner leaves a fingerprint, but models rely little on what surrounds the scan.** Among images of the
   same view, a simple probe can name the machine from a trained model's features (balanced accuracy 0.958
   [0.948, 0.967]; guessing gives 0.33). Yet blanking everything outside the scan area changes only 1.0%
   [0.7, 1.3] of its answers.
3. **Cleaning the image helps at new hospitals.** Cropping to the scan area, removing measurement
   markers and training with synthetic markers raised external balanced accuracy by +0.076
   [+0.056, +0.096] (ConvNeXt-Tiny) and +0.079 [+0.058, +0.099] (EfficientNetV2-S). There is a
   trade-off: the models declined less often but named the wrong anatomy slightly more often.
4. **Training the model to ignore the machine did not help further.** The full pre-registered recipe
   (cleaning, machine-balanced sampling and style augmentation) beat the baseline for one of two
   models: +0.037 [+0.016, +0.058] for ConvNeXt-Tiny, and +0.016 [-0.002, +0.034] for
   EfficientNetV2-S. In a later exploratory comparison, it did worse than cleaning alone in both.
5. **Heat-maps do not show when an answer is right.** More Grad-CAM attention on the annotated anatomy
   did not reliably predict a correct answer; the direction of the link differed between models.

Brackets are 95% confidence intervals that account for several images per patient. Balanced accuracy is the
average, over views, of the share answered correctly. Finding 3 is a pre-registered secondary analysis, and the
counts per 100 scans are exploratory. [Key findings](docs/research/KEY_FINDINGS.md) labels the evidence behind each result.

## Tools you can use

**Clean your own images.** This works without the datasets or a trained model:

```bash
python scripts/clean_ultrasound.py --in my_frames/ --out cleaned/ --size 224 --save-masks
```

It crops each image to the scan area, paints out detected cross-shaped calipers and saves an overlay
for checking. It misses faint calipers and does not remove dotted measurement traces, so check the
overlays. Details and limits: [Input cleaning](docs/research/INPUT_CLEANING.md).

**Check a product at your hospital.** Fill in the [scoring sheet](docs/research/pilot/silent_pilot_scoring_sheet.csv) while the
software runs silently, then summarise it per machine:

```bash
python scripts/pilot_summary.py --sheet my_pilot.csv --min-correct 85 --max-wrong 2
```

## Set up

You need Python 3.11.

```bash
git clone https://github.com/drachmacollector/Ultrasound.git
cd Ultrasound
python -m pip install -r requirements.txt    # enough for the tools, the tests and the checks below
python -m pytest                             # run from the repository root
```

For training or running the models, install `requirements-lock.txt` instead. It has the exact versions, including the
CUDA build of PyTorch. The study used an NVIDIA GPU with 8 GB of memory on Windows. Tests that need the images are skipped when they are missing.

## Check the results without images or a GPU

The predictions for every test image are in `results/preds/<run>/<dataset>.parquet`. These scripts rebuild main results from
them in one to four minutes each:

```bash
python scripts/research/r5_primary_endpoint.py        # pre-registered main result
python scripts/research/e13_per100.py                 # results per 100 scans
python scripts/research/e8_error_concordance.py       # do models fail on the same images?
```

Runs are named `<arm>_<model>_s<seed>`: `legacy` = the six original models, `b0` = baseline, `b1` = cropped, `b2` = cleaned,
`afp` = full recipe. The [glossary](docs/research/METHODS_NOTES.md#1-glossary) has the rest.

Images and trained weights are not in the repository. [Reproduce](docs/research/REPRODUCE.md) gives the command and running
time for every table and figure, and says what each step needs.

## Data

All images are public and de-identified. No new patient data were collected.

| Dataset | Images | Used for | Licence |
|---|---|---|---|
| [FETAL_PLANES_DB](https://doi.org/10.5281/zenodo.3904280) (Spain) | 12,400 | Training, validation and own-hospital test, split by patient | CC BY 4.0 |
| HC18 (Netherlands), from the [biometry benchmark](https://doi.org/10.5522/04/30819911) | 999 | External test only | CC BY-NC-SA 4.0 |
| UCL (UK), from the same benchmark | 424 | External test only | CC BY-NC-SA 4.0 |
| [African fetal planes](https://doi.org/10.5281/zenodo.7540448) (Algeria, Egypt, Ghana, Malawi, Uganda) | 450 | External test only | CC BY 4.0 |

The benchmark's expert landmarks on FETAL_PLANES_DB images are used only to score heat-maps, never for
training. Where to put the files, devices, patient counts and known problems are in the [data cards](docs/research/DATA_CARDS.md).

## Find your way around

| Path | Contents |
|---|---|
| `src/` | Data loading, image cleaning, models, heat-maps, training, evaluation and statistics |
| `scripts/` | Data preparation and the two tools; `scripts/research/` has one script per experiment |
| `configs/` | Baseline settings; `configs/research/` has the study arms |
| `results/` | Tables, JSON results, per-image predictions and [figures](results/figures/STUDY_FIGURES.md) |
| `docs/research/` | Results and methods, [proposal](docs/research/01_RESEARCH_PROPOSAL.md), [pre-registration](docs/research/PREREGISTRATION.md), [research log](docs/research/RESEARCH_LOG.md), and the literature [search log](docs/research/literature_search_log.md) and [evidence table](docs/research/review_evidence_table.csv) |
| `tests/` | Unit tests, including checks for data leakage and frozen splits |
| `checkpoints/`, `logs/`, `archive/` | Records of the six original models, from the [earlier demo](docs/HISTORY.md) |

## Status, citation and contact

The planned experiments and follow-up analyses are complete. A review article based on them has been
submitted to a journal.

To cite this repository, use GitHub's "Cite this repository" button or [CITATION.cff](CITATION.cff):

> Bhadade N. Anatomy or Acquisition? An audit of fetal ultrasound view classifiers. 2026.
> https://github.com/drachmacollector/Ultrasound. Pre-registration: https://osf.io/635sf/overview

For questions or errors, please [open an issue](https://github.com/drachmacollector/Ultrasound/issues).

## Licence

The code is under the [MIT licence](LICENSE). It does not cover scan images or landmarks from third parties, which keep
the licences in the table under [Data](#data). Figures that show scans are credited in the
[figure list](results/figures/STUDY_FIGURES.md).
