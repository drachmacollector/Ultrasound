# Will This AI Ultrasound Tool Work on Our Machines? How Artificial Intelligence Reads Fetal Scans, Why It Fails in New Hospitals, and How Indian Hospitals Can Check It Before Use: A Narrative Review with a Public-data Audit

**Article type:** Review Article (narrative review with a documented literature search and an illustrative re-analysis of public datasets)

**Running head:** AI for fetal ultrasound: check before use

**Authors:** [to be completed: names, degrees, affiliations, ORCiD; a clinician co-author in obstetrics or radiology is recommended]

---

## Abstract

Artificial intelligence (AI) tools that recognise standard fetal ultrasound views are moving from research into products. They promise quality control and decision support where trained sonologists are scarce. Most published tools, however, were developed on images from one or two hospitals and a few machines. Physicians and hospital committees in India are likely to be offered such tools without evidence that they work on locally used equipment.

This review explains in plain language how these tools read a scan and summarises the evidence on why they fail on new machines. We illustrate each point with an audit of public datasets: a training set from one Spanish hospital, and test sets from the Netherlands, the United Kingdom and five African countries.

On scans from hospitals and machines the AI had not seen, a typically built model was correct in about {{E13_per100.models.legacy_convnext_tiny.pooled_external.correct.point|dp=0}} of 100 scans. Most failures were the AI declining to name a view, rather than naming the wrong anatomy. Different AI designs failed on largely the same scans. Measurement calipers left on saved frames changed the AI's answer. A cleaning step that removes on-screen marks and calipers before the AI sees the image helped consistently. Heat-map "explanations" did not tell when the AI was right.

We end with a ten-question pre-adoption checklist, a step-by-step local "silent pilot" protocol with sample-size tables and a free scoring tool, and take-home messages for clinicians.

**Keywords:** Artificial intelligence; Ultrasonography, Prenatal; Deep learning; Validation studies; Diagnostic imaging; India

---

## Introduction

Antenatal ultrasound is now part of routine care for most pregnant women in India. Access, however, is unequal: among all antenatal care components tracked by the National Family Health Survey, the ultrasound test shows the largest gap between the poorest and richest households, at 33.3 percentage points.[1] The quality of a scan depends on the operator and on the machine, and both vary widely between a tertiary centre and a district hospital.

AI could help. A tool that recognises whether a saved image is a correct standard view (for example the trans-thalamic head plane, the abdominal circumference plane or the femur plane) can:
- check that an examination is complete;
- prompt the operator to re-acquire a poor view;
- feed automated measurement.

Research groups report accuracies above 90% for such tools.[2–4] As these tools reach the market, physicians, heads of department and hospital purchase committees will be asked whether to adopt them.

The Indian Council of Medical Research (ICMR) guideline on AI in healthcare asks that AI tools be tested before deployment at each new site. It also asks that validation use data collected independently of the training data, and that tools be validated locally.[5] Published accuracy figures rarely meet this standard, because most come from a held-out portion of the same hospital's images.

This review is written for physicians who will be asked to trust, buy or supervise such tools. It has four aims:
1. to explain, without technical language, how these tools read a scan;
2. to summarise why they fail when moved to a new hospital or machine;
3. to illustrate each failure with numbers from an audit of public datasets;
4. to give practical tools for checking an AI product before it is used on patients.

## Methods of this review

**Literature search.** We searched PubMed in November 2026 with six search strings. They combined fetal ultrasound plane classification, deep learning, external validation, shortcut learning, explainability and India. We screened every unique record by title and abstract (the counts per search are in the search log), and added landmark papers from general medical imaging. A structured evidence table records, for each included study:
- the data sources;
- the number of sites and machines;
- whether external testing and per-machine results were reported;
- how on-screen annotations were handled;
- how explanations were assessed.

The search log, inclusion rules and evidence table are publicly available (see Data availability).

**Illustrative audit.** To make the evidence concrete, we re-analysed public, de-identified datasets.
- **Training data.** The models were trained on FETAL_PLANES_DB, {{E1.n_images}} images from {{E1.n_patients}} patients scanned at one hospital in Barcelona on several machines.[3]
- **External test sets.** These were never used for training:
  - HC18 (Netherlands; {{R2_existing_models.models.convnext_tiny.external.hc18.n_images}} images);[6]
  - a UK subset of a multicentre biometry benchmark ({{R2_existing_models.models.convnext_tiny.external.ucl.n_images}} images);[7]
  - a five-country African fetal-planes set ({{R2_existing_models.models.convnext_tiny.external.african.n_images}} images from Algeria, Egypt, Ghana, Malawi and Uganda).[8]
- **Models.** We evaluated six commonly used AI designs trained the way published tools are usually trained. We then retrained two designs three times each under different input-preparation recipes.
- **Statistics.** Every number below has a 95% confidence interval that accounts for several images coming from the same patient.
- **Pre-registration.** The main comparison of training recipes was registered publicly before any model was trained (Open Science Framework).
- **Labelling.** Analyses added after that registration are labelled *exploratory*.

No new data were collected from patients. This audit is an illustration on research datasets, not a clinical study of any product.

## How an AI tool reads a fetal scan

A view-recognition tool is a *deep-learning classifier*. During development it is shown thousands of saved ultrasound images, each labelled by an expert (for example "trans-thalamic plane" or "femur"). It adjusts millions of internal numbers until its guesses match the labels.

The tool is never told *which* features to use. It uses whatever separates the labels best in the training images. That may be the anatomy a sonologist uses: the cavum septi pellucidi, the stomach bubble, the femoral diaphysis. It may equally be anything else that happens to differ between labels in that hospital's images, such as:
- the machine used for a particular clinic;
- on-screen text;
- the shape of the scan sector;
- measurement calipers placed on certain views.

This behaviour is called *shortcut learning*.[9] It has been documented across medical imaging:
- chest radiograph models that recognised the hospital rather than the disease;[10,11]
- skin-cancer models influenced by surgical ink markings;[12]
- a fracture model that used patient and scanner information.[13]

A tool that relies on a shortcut can score very well on held-out images from its own hospital, because the shortcut is still present there. It then fails when the shortcut changes in a new hospital.

## Why tools fail on a new machine

**The machine leaves a fingerprint in every image.** In our audit, the make and model of the ultrasound machine could be identified from the image features with near-perfect accuracy even *within* a single view type: {{E3.models.convnext_tiny.imagenet.within_class_mean|dp=2,bare}} balanced accuracy. This held even for general-purpose image features that had never been trained on ultrasound.

The training data were also unevenly spread: the share of "non-standard" images differed several-fold between machines (Cramér's V for machine × view {{E1.cramers_v.trainval.machine_x_class8|dp=2,bare}}). A model could therefore partly predict the view from the machine alone. With the anatomy blanked out, a model still identified the view far above chance: {{E4.modes.nonanat_only.summary.bal_acc_8|dp=2,bare}} balanced accuracy against 0.125 by chance.

**What happens on scans from new hospitals.** Figure 1 summarises the result for a typically built model on scans from the three external sources. Out of 100 such scans:
- **{{E13_per100.models.legacy_convnext_tiny.pooled_external.correct.point|dp=0}}** were correctly named;
- **{{E13_per100.models.legacy_convnext_tiny.pooled_external.declined.point|dp=0}}** were *declined*: the AI said the image was "not a standard view" when it was one;
- **{{E13_per100.models.legacy_convnext_tiny.pooled_external.wrong_anatomy.point|dp=0}}** was given the wrong anatomy.

On the model's own hospital's held-out scans, the same model was correct in {{E13_per100.models.legacy_convnext_tiny.fpdb_test.correct.point|dp=0}} of 100. Performance varied by centre: on African scans, between {{E13_per100.african_by_centre.Ghana.legacy_convnext_tiny.correct.point|dp=0}} (Ghana) and {{E13_per100.african_by_centre.Algeria.legacy_convnext_tiny.correct.point|dp=0}} (Algeria) of 100 were correct. An earlier study of the African data reached a similar conclusion: models trained in Europe lose accuracy in African clinics unless they are adapted with local images.[8]

**Two kinds of failure matter differently to a clinician.**
- **Declining is a "loud" failure.** It adds work, because the operator must review or re-acquire the image, but it is unlikely to mislead.
- **Naming the wrong anatomy is a "silent" failure.** A busy operator might accept it.

In our audit, most failures on new scans were declines. Physicians should ask vendors for both numbers separately, because a single accuracy figure hides the difference.

**Failures are shared across AI designs.** Six AI designs, built in quite different ways, largely failed on the *same* external scans: agreement on which scans were wrong, Fleiss' κ {{E8.by_set.pooled_external.fleiss_kappa|dp=2,bare}}. {{E8.by_set.pooled_external.all_wrong_share|pct,bare}} of external scans defeated all six.

This is exploratory, but it matters for purchasing. Buying a "better" or newer AI design does not by itself protect against failure on local machines; the problem lies in the images, not in one product's design.

**Confidence scores are not a reliable safety net.** AI tools give a confidence score with each answer, and one might trust only confident answers. We asked what share of new-hospital scans the AI could handle alone if its answers were accepted only when confident enough to be 95% accurate *(exploratory; an optimistic estimate, because the confidence cut-off was chosen on the same scans)*:
- the typically built model: {{E13_per100.models.legacy_convnext_tiny.pooled_external.ai_alone_95|dp=0,bare}} per 100;
- the same design retrained three times: {{E13_per100.models.b0_convnext_tiny.pooled_external.ai_alone_95|dp=0,bare}} per 100;
- on the African scans: {{E13_per100.models.b0_convnext_tiny.african.ai_alone_95|dp=0,bare}} per 100.

The very wide intervals, and the gap between models that differ only in their training run, show that confidence learned in one hospital is not a dependable guide in another.

## What on the screen misleads the AI

Saved ultrasound frames carry more than anatomy (Figure 2):
- the fan-shaped scan sector against a black background;
- on-screen text (machine name, settings, depth scales);
- the measurement calipers and dotted traces the sonologist placed.

These differ between machines, hospitals and operators.

**Measurement calipers.** Calipers were rare on the training hospital's saved images but common elsewhere. They were detected on {{E12.external_with_markers_by_set.ucl|raw}} UK images and {{E12.external_with_markers_by_set.african|raw}} African images in our test sets. To test their effect directly, we used the same scans with and without calipers *(exploratory)*:
- **Adding calipers.** When synthetic measurement calipers were drawn onto otherwise unchanged scans from the training hospital, the typically built models changed their answer in {{E12.add.legacy.changed.point|dp=1}} of 100 scans. A correct answer turned wrong in {{E12.add.legacy.correct_to_wrong.point|dp=1}} of 100 (average of six designs; Supplementary table).
- **Removing calipers.** When the calipers detected on external scans were digitally removed, the answer changed in {{E12.remove.legacy.changed.point|dp=1}} of 100 of those scans.

The practical point for sonologists is simple. If saved images are to be read by an AI tool, store a frame *before* placing calipers, or ask the vendor how the tool handles them.

**Cleaning the image before the AI sees it.** We built a simple cleaning step and made it freely available. It:
- finds the scan sector;
- removes on-screen text outside it;
- paints out detected calipers;
- presents the cleaned sector to the AI without distorting its shape (Figure 2).

Models retrained on cleaned images had a higher balanced accuracy on new-hospital scans than the same designs trained on raw images. The difference was {{R5_primary.per_backbone.convnext_tiny.b2_vs_b0|bare}} and {{R5_primary.per_backbone.tf_efficientnetv2_s.b2_vs_b0|bare}} for the two designs (pre-registered secondary analysis).

Per 100 new-hospital scans, cleaning:
- reduced declines by {{E13_per100.b2_minus_b0.convnext_tiny.pooled_external.declined|dp=0,bare}};
- increased wrong-anatomy answers by {{E13_per100.b2_minus_b0.convnext_tiny.pooled_external.wrong_anatomy|dp=0,bare}} *(exploratory)*.

This trade-off matters clinically. Some declines became correct answers, and a few became silent errors.

The same cleaning also helped an independent, publicly released AI model built specifically for fetal ultrasound (FetalCLIP).[14] Its balanced accuracy on new-hospital scans rose by {{R5_fm_probe.paired_letterbox_minus_resize.pooled|bare}}.

**Cleaning did not solve the problem.** Even after cleaning, the two designs still tended to fail on the same difficult scans, far more often than chance *(exploratory)*. Cleaning is a sensible minimum, not a guarantee.

## A common fix that made things worse

Developers often try to make an AI "machine-independent" during training:
- by showing it equal numbers of images from each machine (balanced sampling);
- by randomly altering brightness and texture to imitate other machines.

We tested both, alone and together, on top of image cleaning *(exploratory)*.
- **Balanced sampling by machine** *lowered* accuracy on new-hospital scans in both designs: {{E9.per_backbone.convnext_tiny.components_vs_b2.b2smp-b2|bare}} and {{E9.per_backbone.tf_efficientnetv2_s.components_vs_b2.b2smp-b2|bare}}. It mainly did so by making the AI decline more scans.
- **Style alteration** did not help either.

Our pre-registered test of the full combined recipe found a benefit for one of the two designs only: {{R5_primary.per_backbone.convnext_tiny.afp_vs_b0|bare}} and {{R5_primary.per_backbone.tf_efficientnetv2_s.afp_vs_b0|bare}}. That benefit came from the cleaning step, not from the machine-balancing steps.

The lesson for purchasers: a vendor's claim that a model was "trained to be device-independent" is not evidence that it works on your device. Only testing on your device is.

## Can heat-map "explanations" be trusted?

Many AI products show a coloured heat map over the image, suggesting where the AI "looked". Such maps reassure users when they cover the expected anatomy. Studies in other fields have shown that common heat-map methods can produce plausible maps even from models that have learned nothing.[15] They also often fail to locate abnormalities accurately.[16,17]

We tested this directly in a pre-registered analysis. We measured how much of each heat map fell on the anatomy outlined by experts (head, abdomen, femur) and asked whether more on-anatomy heat predicted a correct answer on new-hospital scans. It did not do so reliably in both designs (pre-registered claim supported: {{R5_evaluation.p3b_confirmatory.confirmed}}). In one design, more on-anatomy heat even went with *more* errors.

A heat map that "looks right" is therefore not evidence that an answer is right. User studies with clinicians are needed before heat maps are used for reassurance.[18]

## What this means for Indian hospitals

India uses a very wide range of ultrasound machines, from high-end systems in tertiary centres to portable and older units in district and private practice. A tool validated on one or two premium machines abroad has, on present evidence, no claim to accuracy on these. The ICMR guideline places responsibility for pre-deployment testing at each new site, and for local validation, on the deploying institution as well as the developer.[5] Reporting standards for AI studies ask for the same external, per-site evidence.[19,20] India-specific models are possible and have been externally validated for other obstetric tasks,[21] and AI-assisted point-of-care ultrasound is being studied for underserved settings.[22]

**Ten questions to ask before adopting a fetal-ultrasound AI tool.** Table 1 lists them, each with the reason from this review and what a good answer looks like.

**A local "silent pilot" before clinical use** (Box 1). We recommend that any hospital adopting such a tool first runs it silently on its own scans, from its own machines, for a fixed number of cases. The AI's output is recorded but not shown to the operator. It is then compared with the sonologist's view label.

How many scans are needed is set out in Table 2.
- If the tool is truly 90% accurate, about {{E14_pilot.precision.90.pm5}} scans per machine give an estimate within about ±5 percentage points.
- If no silent wrong-anatomy error is seen in {{E14_pilot.zero_events_n.below_2}} scans, the hospital can be reasonably confident (95%) that such errors occur in fewer than 2 of 100 scans.

A free scoring sheet and summary script turn the pilot into per-machine results with confidence intervals and a pass/fail verdict against thresholds the hospital sets in advance (see Data availability).

**Legal and ethical points.** View-recognition tools do not determine fetal sex. However, ultrasound images and records in India fall under the Pre-Conception and Pre-Natal Diagnostic Techniques (PC-PNDT) Act, which governs registration, records and their handling.[23] Any pilot must keep scans de-identified and within the institution. It needs approval from the institutional ethics committee where its rules require it.

### Table 1. Ten questions to ask before adopting a fetal-ultrasound AI tool

| # | Question to the vendor or developer | Why it matters (evidence in this review) | A good answer |
|---|---|---|---|
| 1 | Was the tool tested on hospitals and machines **not** used to build it? | Accuracy fell from {{E13_per100.models.legacy_convnext_tiny.fpdb_test.correct.point|dp=0}} to {{E13_per100.models.legacy_convnext_tiny.pooled_external.correct.point|dp=0}} per 100 scans on new hospitals | Named external sites, with results per site |
| 2 | Are results reported **per machine model**, including ones like ours? | Machines leave a fingerprint the AI can use | A table per machine; ideally our make and model |
| 3 | How often does it **decline** a true standard view, and how often does it name the **wrong anatomy**? | Most failures were declines (extra work); a few were silent errors | Both rates reported separately |
| 4 | How does it handle **calipers, text and annotations** on saved frames? | Adding calipers changed {{E12.add.legacy.changed.point|dp=0}} of 100 answers | A stated cleaning step, or results on annotated frames |
| 5 | Does a **cleaning step** remove the screen, text and calipers before analysis? | Cleaning improved accuracy on new hospitals in both designs we retrained and in a separate foundation model | Yes, described and testable |
| 6 | What does the **confidence score** mean on a new machine? | Confidence from one hospital did not carry over | Calibration shown on external machines; a stated rule for when to defer |
| 7 | Are **heat-map explanations** validated? | On-anatomy heat did not predict correct answers | Evidence that maps track correctness, or no claim of reassurance |
| 8 | Was the training data checked for **machine–label imbalance**? | The AI could partly predict the view from the machine | An audit of machine × view counts |
| 9 | Can we run a **silent local pilot** on our own scans first? | Only local testing shows local performance (ICMR) | Yes, with access to raw outputs |
| 10 | How are **data protected** (de-identification, storage, PC-PNDT records)? | Legal obligations in India | Written data-handling terms; no export of identifiable scans |

### Box 1. A local "silent pilot" in seven steps

1. **Decide in advance** what is acceptable, for example: lower 95% bound of correct ≥ 85 per 100, and upper bound of wrong anatomy < 2 per 100. Record these thresholds before starting.
2. **Choose scans.** Use consecutive routine examinations from *each* machine the tool will be used on, one saved frame per view per patient. Use Table 2 for the number.
3. **Run the AI silently.** Record its output without showing it to the operator.
4. **Reference label.** The sonologist labels each frame's view as usual; a second reader adjudicates disagreements on a sample.
5. **Score** each frame as correct, declined or wrong anatomy on the free scoring sheet, noting the machine and whether calipers are on the frame.
6. **Summarise per machine** with confidence intervals (free script) and compare with the thresholds from step 1.
7. **Decide and document.** Go, go only on some machines, or no-go. Repeat after a software update or a new machine.

### Table 2. Scans needed per machine for a silent pilot (95% confidence intervals)

| Expected correct per 100 | Scans for ±5 points | Scans for ±3 points |
|---|---|---|
| 80 | {{E14_pilot.precision.80.pm5}} | {{E14_pilot.precision.80.pm3}} |
| 85 | {{E14_pilot.precision.85.pm5}} | {{E14_pilot.precision.85.pm3}} |
| 90 | {{E14_pilot.precision.90.pm5}} | {{E14_pilot.precision.90.pm3}} |
| 95 | {{E14_pilot.precision.95.pm5}} | {{E14_pilot.precision.95.pm3}} |

If **no** wrong-anatomy error is seen, the scans needed to show that such errors occur in fewer than 5, 2 or 1 per 100 scans are {{E14_pilot.zero_events_n.below_5}}, {{E14_pilot.zero_events_n.below_2}} and {{E14_pilot.zero_events_n.below_1}}. With 100 error-free scans, the upper 95% bound is {{E14_pilot.zero_events_upper.100}} per 100.

## Take-home messages for clinicians

- Published accuracy for fetal-ultrasound AI usually comes from the developer's own hospital. On scans from new hospitals and machines, a typically built tool was correct in about {{E13_per100.models.legacy_convnext_tiny.pooled_external.correct.point|dp=0}} of 100, compared with {{E13_per100.models.legacy_convnext_tiny.fpdb_test.correct.point|dp=0}} at home.
- Ask for two numbers, not one: how often the tool *declines* a correct view (extra work) and how often it names the *wrong anatomy* (silent error).
- Calipers, on-screen text and the scan sector can mislead AI. Save an unannotated frame for AI, and prefer tools that clean the image first.
- A newer or "device-independent" AI design is not proof of performance on your machine. Different designs failed on the same scans.
- Heat maps that "look right" do not show that the answer is right.
- Before clinical use, run a short silent pilot on your own machines with thresholds fixed in advance (Box 1, Table 2). This is what the ICMR guideline expects.

## Limitations

- The audit used public research datasets from Europe and Africa, not Indian hospitals or Indian machines.
- The external sets are modest in size, and the views available differ between them.
- The tools studied are research models, not commercial products.
- Several findings were added after the pre-registered analysis and are exploratory; they need confirmation on new data.
- The caliper detector finds bright cross-shaped calipers well but misses faint ones and dotted traces.
- No conclusion here concerns patient outcomes. The aim is to help clinicians ask the right questions and test tools locally.

## Way forward

- **Indian multi-machine validation.** A prospective, ethics-approved validation across Indian public and private facilities and machine types, using the silent-pilot protocol in Box 1, is the next step.
- **Clinician-marked key structures.** Expert outlining of the anatomy that defines each view would allow a stricter test of whether AI looks at the right anatomy.
- **Vendor reporting.** Procurement bodies could require vendors to report per-machine external results, decline and wrong-anatomy rates separately, and handling of calipers. These are simple additions with direct value to the physicians who supervise these tools.

## Declarations

- **Ethics approval and consent:** Not applicable. This study used only publicly available, de-identified datasets released for research under their respective licences and original ethics approvals. No new data were collected from human participants.
- **Data and code availability:** The analysis code, per-image predictions, and the tools described (image-cleaning tool, silent-pilot scoring sheet and summary script) are available at [repository link to be added]. The datasets are available from their original publishers.[3,6–8]
- **Pre-registration:** The primary comparison of training recipes was registered on the Open Science Framework before model training (https://osf.io/635sf).
- **Reporting checklist:** SANRA (Scale for the Assessment of Narrative Review Articles), uploaded with the submission.
- **Conflicts of interest:** [to be completed]
- **Funding:** [to be completed]
- **Author contributions (CRediT):** [to be completed]

## Figures

- **Figure 1.** Out of 100 fetal scans from hospitals and machines the AI never saw: a typically built model vs the same design trained on cleaned images. Grey: correct view; blue: AI declines ("not a standard view"), which means extra work; orange: AI names the wrong anatomy, a silent error. Source: `E13_per100_icons.pdf`.
- **Figure 2.** What the AI sees. Saved frames from the public African dataset (CC BY 4.0) as stored, what the cleaning step finds (scan sector, on-screen text, calipers), and the cleaned image shown to the AI. Note that the dotted measurement trace remains in Example 1 (a known limitation). Source: `clinical_fig_what_ai_sees.pdf`.
- **Figure 3 (optional).** Heat-map examples on expert-outlined anatomy (`review_fig3_saliency.pdf`).

## References

1. Chi H, Jung S, Subramanian SV, Kim R. Socioeconomic and geographic inequalities in antenatal and postnatal care components in India, 2016–2021. Sci Rep. 2024;14:10221.
2. Fiorentino MC, Villani FP, Di Cosmo M, Frontoni E, Moccia S. A review on deep-learning algorithms for fetal ultrasound-image analysis. Med Image Anal. 2023;83:102629.
3. Burgos-Artizzu XP, Coronado-Gutiérrez D, Valenzuela-Alcaraz B, et al. Evaluation of deep convolutional neural networks for automatic classification of common maternal fetal ultrasound planes. Sci Rep. 2020;10:10200.
4. Baumgartner CF, Kamnitsas K, Matthew J, et al. SonoNet: real-time detection and localisation of fetal standard scan planes in freehand ultrasound. IEEE Trans Med Imaging. 2017;36:2204–15.
5. Indian Council of Medical Research. Ethical guidelines for application of artificial intelligence in biomedical research and healthcare. New Delhi: ICMR; 2023.
6. van den Heuvel TLA, de Bruijn D, de Korte CL, van Ginneken B. Automated measurement of fetal head circumference using 2D ultrasound images. PLoS One. 2018;13:e0200412.
7. Di Vece C, Mao Z, Avisdris N, et al. A multicentre benchmark dataset for comprehensive landmark-based fetal ultrasound biometry. Sci Rep. 2026;16:17405.
8. Sendra-Balcells C, Campello VM, Torrents-Barrena J, et al. Generalisability of fetal ultrasound deep learning models to low-resource imaging settings in five African countries. Sci Rep. 2023;13:2728.
9. Geirhos R, Jacobsen JH, Michaelis C, et al. Shortcut learning in deep neural networks. Nat Mach Intell. 2020;2:665–73.
10. Zech JR, Badgeley MA, Liu M, Costa AB, Titano JJ, Oermann EK. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: a cross-sectional study. PLoS Med. 2018;15:e1002683.
11. DeGrave AJ, Janizek JD, Lee SI. AI for radiographic COVID-19 detection selects shortcuts over signal. Nat Mach Intell. 2021;3:610–9.
12. Winkler JK, Fink C, Toberer F, et al. Association between surgical skin markings in dermoscopic images and diagnostic performance of a deep learning convolutional neural network for melanoma recognition. JAMA Dermatol. 2019;155:1135–41.
13. Badgeley MA, Zech JR, Oakden-Rayner L, et al. Deep learning predicts hip fracture using confounding patient and healthcare variables. NPJ Digit Med. 2019;2:31.
14. Maani F, Saeed N, Saleem T, et al. FetalCLIP: a visual-language foundation model for fetal ultrasound image analysis [Preprint]. arXiv:2502.14807. 2025.
15. Adebayo J, Gilmer J, Muelly M, Goodfellow I, Hardt M, Kim B. Sanity checks for saliency maps. In: Advances in Neural Information Processing Systems 31 (NeurIPS 2018). [proceedings citation to be checked]
16. Arun N, Gaw N, Singh P, et al. Assessing the trustworthiness of saliency maps for localizing abnormalities in medical imaging. Radiol Artif Intell. 2021;3:e200267.
17. Saporta A, Gui X, Agrawal A, et al. Benchmarking saliency methods for chest X-ray interpretation. Nat Mach Intell. 2022;4:867–78.
18. Bashir Z, Lin M, Feragen A, et al. Clinical validation of explainable AI for fetal growth scans through multi-level, cross-institutional prospective end-user evaluation. Sci Rep. 2025;15:2074.
19. Tejani AS, Klontzas ME, Gatti AA, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 update. Radiol Artif Intell. 2024;6:e240300.
20. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378.
21. Gadekar VP, Damaraju N, Xavier A, et al. Development and external validation of Indian population-specific Garbhini-GA2 model for estimating gestational age in second and third trimesters. Lancet Reg Health Southeast Asia. 2024;25:100362.
22. Self A, Chen Q, Desiraju BK, et al. Developing clinical artificial intelligence for obstetric ultrasound to improve access in underserved regions: protocol for a Computer-Assisted Low-Cost Point-of-Care UltraSound (CALOPUS) study. JMIR Res Protoc. 2022;11(9):e37374.
23. Government of India. The Pre-Conception and Pre-Natal Diagnostic Techniques (Prohibition of Sex Selection) Act, 1994. [citation details to be checked]
