# Anatomy or Acquisition?

**Do fetal ultrasound classifiers recognise the anatomy, or the machine that took the picture?**

This study audits deep-learning models that name the standard view in a fetal ultrasound image
(head, abdomen, femur, and so on). The models are trained on one public dataset from Barcelona, then
tested on images from the Netherlands, the UK and five African countries. The main experiment was
[pre-registered on OSF](https://osf.io/635sf/overview) before training.

> This is research code, not a medical device. It makes no clinical or regulatory claims.

## Main findings

1. **Performance drops at new hospitals, mostly through refusals.** Out of 100 scans, a typically
   built model (ConvNeXt-Tiny) gave:

   | | correct | declined ("not a standard view") | wrong anatomy |
   |---|---|---|---|
   | Own hospital | 94 [93, 95] | 2 [2, 3] | 4 [3, 4] |
   | New hospitals | 82 [80, 84] | 17 [15, 20] | 1 [0, 1] |

2. **The scanner leaves a fingerprint, but models rely little on what surrounds the scan.** A simple
   probe can identify the machine from a trained model's features (balanced accuracy 0.958
   [0.948, 0.967]). Yet blanking everything outside the scan area changes only 1.0% [0.7, 1.3] of
   its answers.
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

Brackets are 95% confidence intervals that account for several images per patient. Finding 3 is a
pre-registered secondary analysis and the counts per 100 scans are exploratory.
[Key findings](docs/research/KEY_FINDINGS.md) labels the evidence behind each result, and
[Results](docs/research/RESULTS.md) has every number.

## Clean your own images

The cleaning step works on its own, without the datasets or a trained model:

```bash
python scripts/clean_ultrasound.py --in my_frames/ --out cleaned/ --size 224 --save-masks
```

It crops each image to the scan area, paints out detected cross-shaped calipers and saves an overlay
for checking. It misses faint calipers and does not remove dotted measurement traces, so check the
overlays. Details and limits: [Input cleaning](docs/research/INPUT_CLEANING.md).

## Set up and reproduce

You need Python 3.11. Training and most model evaluation also need an NVIDIA GPU; the study used one
with 8 GB of memory, on Windows.

```bash
git clone https://github.com/drachmacollector/Ultrasound.git
cd Ultrasound
python -m pip install -r requirements.txt    # exact versions: requirements-lock.txt
python -m pytest                             # run from the repository root
```

Images and trained weights are not in the repository. The per-image predictions of the study models are in
`results/preds/<run>/<dataset>.parquet`. Tests that need the image
data are skipped when it is missing. [Reproduction guide](docs/research/REPRODUCE.md) lists the command
and running time for each table and figure.

## Data

All images are public and de-identified. No new patient data were collected.

| Dataset | Images | Used for | Licence |
|---|---|---|---|
| [FETAL_PLANES_DB](https://doi.org/10.5281/zenodo.3904280) (Spain) | 12,400 | Training, validation and own-hospital test, split by patient | CC BY 4.0 |
| HC18 (Netherlands), from the [biometry benchmark](https://doi.org/10.1038/s41598-026-47854-3) | 999 | External test only | CC BY-NC-SA 4.0 and HC18 challenge terms |
| UCL (UK), from the same benchmark | 424 | External test only | CC BY-NC-SA 4.0 |
| [African fetal planes](https://doi.org/10.5281/zenodo.7540448) (Algeria, Egypt, Ghana, Malawi, Uganda) | 450 | External test only | CC BY 4.0 |

The benchmark's expert landmarks on FETAL_PLANES_DB images are used only to score heat-maps, never for
training. Devices, patient counts and known problems are in the [data cards](docs/research/DATA_CARDS.md).

## Find your way around

| Path | Contents |
|---|---|
| `src/` | Data loading, image cleaning, models, heat-maps, training, evaluation and statistics |
| `scripts/research/` | One script per experiment |
| `configs/` | Baseline settings; `configs/research/` has the study arms |
| `results/` | Tables, JSON results and [figures](results/figures/STUDY_FIGURES.md) |
| `docs/research/` | [Proposal](docs/research/01_RESEARCH_PROPOSAL.md), [pre-registration](docs/research/PREREGISTRATION.md), [plans](docs/research/plans/), [walkthroughs](docs/research/walkthroughs/) and [research log](docs/research/RESEARCH_LOG.md) |
| `tests/` | Unit tests, including checks for data leakage and frozen splits |
| `archive/` | FetScan, the real-time demo this project began as; no longer maintained |

## Status

The planned experiments and follow-up analyses are complete. A review article based on them has been
submitted to a journal.

This public history starts at the first public release. The plan registered on OSF before training is
[PREREGISTRATION.md](docs/research/PREREGISTRATION.md), unchanged;
[Gate G4](docs/research/GATE_G4.md) explains how to check it.

## Licence

The code is under the [MIT licence](LICENSE). It does not cover scan images, landmarks or dataset
documentation from third parties, which keep the licences in the table under [Data](#data). Figures that
show scans are credited in the [figure list](results/figures/STUDY_FIGURES.md). The three video contact
sheets in `archive/` come from the [IUGC dataset](https://doi.org/10.5281/zenodo.17655183) (CC BY 4.0).
