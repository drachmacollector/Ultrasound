# Data cards

Where each dataset comes from, how it is used, where to put it and what to watch out for. No new human data were collected;
every dataset is public and de-identified. Facts that shape the analysis are explained in [Methods notes, section 2](METHODS_NOTES.md#2-data-facts).

**Licences** were checked at the source records on 2026-12-30.

## Where to put the files

The images are not in this repository. The scripts expect this layout:

```
data/raw/
├── fetal_planes_db/
│   ├── FETAL_PLANES_DB_data.csv
│   └── Images/*.png
├── ucl_hc18/                              landmark benchmark (FP, HC18, UCL)
│   ├── images/{FP,HC18,UCL}/{Head,Abdomen,Femur}/    HC18 has Head only
│   └── annotations/{FP,HC18,UCL}/{Head,Abdomen,Femur}.csv
└── african_planes/
    ├── African_planes_database.csv
    └── {Algeria,Egypt,Ghana,Malawi,Uganda}/*.png
data/external_models/fetalclip/            only for the FetalCLIP probe
```

The benchmark also ships a combined folder, `MULTICENTRE`. It repeats the training images, so the study never uses it.

## 1. FETAL_PLANES_DB: training, validation and own-hospital test

| field | value |
|---|---|
| Source | Burgos-Artizzu XP, et al. *Sci Rep* 2020;10:10200. doi:10.1038/s41598-020-67076-5. Data: [Zenodo 3904280](https://doi.org/10.5281/zenodo.3904280) |
| Licence | CC BY 4.0 |
| Centre | BCNatal, Barcelona (two hospitals) |
| Images / patients | 12,400 images. Patient-disjoint splits: train 6,106 / 772 patients; validation 1,023 / 124; test 5,271 / 896. They are frozen (`data/splits/SPLITS_SHA256.txt`) |
| Machines | Aloka (5,114), Voluson E6 (5,862), Voluson S10 (1,082), other (342) |
| Classes | 8: three brain planes (trans-cerebellum, trans-thalamic, trans-ventricular), abdomen, femur, thorax, maternal cervix, Other |
| Exclusions | None |
| Watch out for | Machine and class are linked: 'Other' is 65% of Aloka and 14% of Voluson E6 training images. Voluson S10 is almost absent from training (11 images). Image size nearly identifies the machine. Frames carry device names, settings, rulers and orientation marks. File names contain patient numbers, so they never appear on figures |

## 2. Landmark benchmark: FP, HC18 and UCL

| field | value |
|---|---|
| Source | Di Vece C, Mao Z, Avisdris N, et al. A multicentre benchmark dataset for comprehensive landmark-based fetal ultrasound biometry. *Sci Rep* 2026;16:17405. doi:10.1038/s41598-026-47854-3. Data: [UCL Research Data Repository](https://doi.org/10.5522/04/30819911) |
| Licence | CC BY-NC-SA 4.0. The original HC18 release (van den Heuvel TLA, et al. *PLoS One* 2018;13:e0200412; [Zenodo 1327317](https://doi.org/10.5281/zenodo.1327317)) is CC BY 4.0 |
| Size | 4,513 images, 1,904 people, seven devices |
| FP subset | 3,090 images, **identical to FETAL_PLANES_DB images**. Used **only to score heat-maps**: validation images (238) for development, test images (1,486) for reporting. Never used for training |
| HC18 subset | 999 head images, 806 patients, GE Voluson E8/730, Radboud UMC (Netherlands). External test only |
| UCL subset | 424 images (head 159, abdomen 130, femur 135), 51 patients, GE Voluson (model not stated), UCLH (UK). External test only |
| Landmarks | Head: two diameters (trans-thalamic plane only). Abdomen: two diameters. Femur: length |
| Exclusions | Images with implausible landmarks are left out of the main heat-map analysis: 5 test, 1 validation, 2 UCL. A sensitivity analysis includes them |
| Watch out for | The patient columns are empty, so patient IDs come from file names. In a sample, about 2.7% of FP head images had a landmark outside the image. The `Split` column does not match our splits and is ignored |

## 3. African fetal planes: external test

| field | value |
|---|---|
| Source | Sendra-Balcells C, Campello VM, Torrents-Barrena J, et al. *Sci Rep* 2023;13:2728. doi:10.1038/s41598-023-29490-3. Data: [Zenodo 7540448](https://doi.org/10.5281/zenodo.7540448), file `Zenodo_dataset.tar.xz` |
| Licence | CC BY 4.0 |
| Images / patients | 450 images, 127 patients |
| Classes | Head 125, abdomen 125, femur 125, thorax 75 |
| Use | External test only. The authors' `Train` column is ignored |

| Country (centre) | Machine | Images | Image size |
|---|---|---|---|
| Algeria (EPH Kouba, Clinique des Lilas) | GE Voluson S8 | 100 | 500×430 |
| Egypt (Sayedaty Center) | GE Voluson P8 | 100 | 400×450, colour file |
| Ghana (KBTH Polyclinic, Accra) | EDAN DUS 60 | 75, no thorax | 500×500 |
| Malawi (Queen Elizabeth Central Hospital) | Mindray DC-N2 | 100 | 500×400 |
| Uganda (Mulago National Referral Hospital) | Siemens ACUSON X600 | 75, no thorax | 600×500 |

**Watch out for:** `Patient_num` repeats between countries, so patient IDs include the country. The authors cropped the images to the
scan area and removed logos and controls, unlike the training images. Calipers are frequent in Ghana and Uganda.

## 4. Image audit labels

`data/processed/audit/` holds yes/no ratings of 300 training-hospital images and 42 external images (calipers, on-screen text), plus
checks of the scan-area outline and the landmarks. **A vision model gave these ratings from contact sheets, not a person.** It did not see
the detector's output when it rated calipers and text. They were used to decide whether the detectors were good enough ([Gate G1](GATE_G1.md)),
not as labels for any classifier. `scripts/audit_sheets.py` rebuilds the sheets for a human check.

## 5. FetalCLIP weights (secondary experiment)

| field | value |
|---|---|
| Model | FetalCLIP image encoder, ViT-L/14, 224 px. Maani F, et al. arXiv:2502.14807 |
| Where | Code: https://github.com/BioMedIA-MBZUAI/FetalCLIP. Weights: https://huggingface.co/numansaeed/fetalclip-model |
| Licence | CC BY-NC 4.0 (the code repository's LICENSE file, checked 2026-11-13) |
| Watch out for | It was pre-trained on about 210,000 images from one hospital in Abu Dhabi. Overlap with the datasets above is not documented, so results with it are secondary |

A sixth source, the NatalIA phantom videos, was used only in the [earlier demo](../HISTORY.md) and in no analysis here.
