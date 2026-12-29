# From FetScan to "Anatomy or Acquisition?"

This repository began as **FetScan**, a real-time demo that named the standard view in a fetal ultrasound video. While testing
it on scans from other hospitals, we found a failure we could not explain. Explaining it became the present study.

| Period | What happened |
|---|---|
| July 2026 | Data pipeline, patient-level splits, six classifiers trained |
| August 2026 | Real-time video pipeline, smoothing, web interface, tests on other devices |
| Early November 2026 | Internal audit of the demo; decision to change direction |
| 12–14 November 2026 | The study: data checks, audits, OSF pre-registration, training and evaluation |
| December 2026 | Review article written and submitted; repository made public |

## What FetScan was

FetScan took a webcam stream or a video file and labelled each moment as one of seven standard views (three brain planes,
abdomen, femur, thorax, maternal cervix) or "Other". It ran on a laptop with an 8 GB graphics card. It was a portfolio demo
for non-expert operators, never a clinical product.

**What we built**

- **Classifiers.** Six ImageNet-pretrained networks were fine-tuned on FETAL_PLANES_DB: ConvNeXt-Tiny, EfficientNetV2-S,
  EfficientNet-Lite0, MobileNetV3-Large, RepVGG-A1 and RepVGG-A2. Patients never crossed between training, validation and test.
- **Real-time pipeline.** Separate capture and inference threads ran at about 24 frames per second.
- **Label smoothing.** A moving average with a switching threshold and a minimum hold time, followed by a majority filter,
  stopped the on-screen label from flickering.
- **Grad-CAM overlay.** A heat-map and an approximate box showed where the model was "looking".
- **Interfaces.** A desktop window with a performance display, and a Streamlit page that returned an annotated video.

**What we tried and dropped**

- Focal loss and a contrast-attention module (ACAM) did not beat the plain class-weighted model.
- A combined detection and classification model was only trained briefly. It learned from the HC18 and UCL images, which the
  study needed as untouched test sets, so it was deleted.

**What it achieved** (original figures: one training run per model, intervals not corrected for repeated images of a patient)

| Test | Result |
|---|---|
| Own-hospital test images, ConvNeXt-Tiny | macro-F1 0.893 |
| Scans from the Netherlands and the UK (HC18, UCL) | 83.6% correct, against 95.8% on the same views at the own hospital |
| Label changes on 46 video clips | 90.9% fewer after the first smoothing step |
| Phantom scanned by untrained volunteers (NatalIA) | 4.6% of standard views recognised |
| Delay before a new view was shown | 489 ms on synthetic clips; on the phantom, none of 14 changes settled in time |

## Why the project turned

The internal audit in November 2026 found good engineering but no research finding, and three reasons not to continue as planned:

1. **Limited need.** Trained sonographers rarely need software to tell them which view they are looking at.
2. **No way to test it.** No public dataset marks view changes in video of real patients, so the real-time claims could not be checked.
3. **A crowded field.** Many papers already report high accuracy on FETAL_PLANES_DB. One more model would add little.

One result stood out. On scans from new hospitals, the model rarely mistook one body part for another. It said "Other": 180 of
its 194 errors on head images were refusals. The training data offered a possible reason. "Other" made up 65% of the training
images from one machine (Aloka) and 14% from another (Voluson E6). The models might have learned the machine as well as the anatomy.

## How it became the study

- **The question** changed from "can we name the view in real time?" to "what do these models rely on, and does it explain why
  they fail elsewhere?" The [proposal](research/01_RESEARCH_PROPOSAL.md) set out the predictions before the analysis.
- **The six demo models became the subjects.** They were frozen, re-tested with patient-level statistics and audited. The
  re-test reproduced the demo's figures ([Gate G2](research/GATE_G2.md)). It withdrew one claim: RepVGG-A1 was not the best model on new devices.
- **New test data** came from five African countries, and expert landmarks were used to check the heat-maps.
- **The fix was pre-registered.** A training recipe meant to reduce reliance on the machine was
  [registered on OSF](https://osf.io/635sf/overview) before it was trained. It helped one of two models. Cleaning the image alone helped both more.
- **The article** turns the findings into advice for physicians who are offered such tools. The results are in
  [Key findings](research/KEY_FINDINGS.md).

## Where the demo is now

The demo code is no longer in the current files. Browse it as it was at commit
[`b854a34`](https://github.com/drachmacollector/Ultrasound/tree/b854a34b2c877acd2824e69046ba516171a6804c), or check it out:

```bash
git switch --detach b854a34
```

It is not maintained. Three of its reports remain in [`archive/docs/`](../archive/docs/), because the study's reproduction check quotes them:
[evaluation](../archive/docs/EVAL_REPORT.md), [training experiments](../archive/docs/EXPERIMENTS.md) and
[comparison on other devices](../archive/docs/CROSS_DEVICE_BACKBONE_COMPARISON.md). Links inside them point to files at that commit.
