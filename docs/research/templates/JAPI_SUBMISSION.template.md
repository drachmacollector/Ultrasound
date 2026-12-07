<!-- PART: main -->
# Will an Artificial Intelligence Fetal Ultrasound Tool Work on Our Machines? A Narrative Review with an Illustrative Audit of Public Datasets

## Abstract

Software that uses artificial intelligence to recognise standard fetal ultrasound views is moving from research into products, with the promise of quality control where trained sonologists are scarce. Most published tools were developed on images from one hospital and a few machines, and physicians in India may be asked to adopt them without evidence that they work on local equipment. This narrative review explains in plain language how such software reads a scan, summarises why it fails on new machines, and illustrates each point with an audit of public datasets from Spain, the Netherlands, the United Kingdom and five African countries. On scans from hospitals it had never seen, a typically built model was correct in {{E13_per100.models.legacy_convnext_tiny.pooled_external.correct.point|dp=0}} of 100 scans, against {{E13_per100.models.legacy_convnext_tiny.fpdb_test.correct.point|dp=0}} of 100 at its own hospital. Most failures were refusals to name a view rather than wrong anatomy, and different designs failed on largely the same scans. Removing on-screen text and measurement calipers before analysis improved accuracy modestly, and heat-map explanations did not show when an answer was right. We provide ten questions to ask a vendor, a seven-step local silent pilot with sample-size tables, and take-home messages for clinicians.

**Keywords:** Deep learning; Ultrasonography, prenatal; Image processing, computer-assisted; Validation study; Quality assurance, health care; India

<!-- BODY START -->
## Introduction

Antenatal ultrasound is routine for most pregnant women in India, yet access is unequal. Of all antenatal care components tracked by the National Family Health Survey, the ultrasound test shows the widest gap between the poorest and richest households, 33.3 percentage points [1]. Scan quality depends on the operator and the machine, and both vary between tertiary centres and district hospitals.

Artificial intelligence (AI) could help. Software that recognises whether a saved image is a correct standard view, such as the trans-thalamic head or femur plane, can check that an examination is complete, prompt re-acquisition of a poor view and feed automated measurement. Research groups report accuracies above 90% for such tools [2–4]. Recent articles in this journal have discussed the promise of AI for rural care, general practice and intensive care [5–7]. What physicians still lack is a practical way to judge whether a particular product works on their own machines.

The Indian Council of Medical Research (ICMR) guideline on AI in healthcare expects tools to be tested before deployment at each new site and validated locally, on data independent of the training data [8]. Most published accuracy figures do not meet this standard; they come from held-out images of the developer's own hospital.

This review, written for physicians who will be asked to trust, buy or supervise such tools, explains how they read a scan and why they fail at new hospitals, illustrates each failure with public data, and offers practical tools for checking a product before patient use.

## Methods

**Literature search.** We searched PubMed on 13 November 2026 with six search strings combining fetal ultrasound plane classification, deep learning, external validation, shortcut learning, explainability and India. All 376 unique records were screened by title and abstract, and landmark general medical imaging papers were added. The search log and evidence table are publicly available (see Data availability statement).

**Illustrative audit.** We re-analysed public, de-identified datasets. Models were trained on FETAL_PLANES_DB, {{E1.n_images}} images from {{E1.n_patients}} patients scanned at one hospital in Barcelona on several machines [3]. They were tested, never trained, on HC18 from the Netherlands ({{R2_existing_models.models.convnext_tiny.external.hc18.n_images}} images) [9], a United Kingdom subset of a multicentre biometry benchmark ({{R2_existing_models.models.convnext_tiny.external.ucl.n_images}} images) [10] and a five-country African set ({{R2_existing_models.models.convnext_tiny.external.african.n_images}} images from Algeria, Egypt, Ghana, Malawi and Uganda) [11]. We evaluated six commonly used network designs trained in the usual way, then retrained two designs three times each under different input-preparation recipes. The main comparison of recipes was registered on the Open Science Framework before training; later analyses are labelled exploratory. Every estimate carries a 95% confidence interval (CI) that allows for several images coming from the same patient. No data were collected from patients. The audit illustrates the evidence on research datasets; it is not a clinical evaluation of any product.

## How the Software Reads a Fetal Scan

A view-recognition tool is a deep-learning classifier. During development it is shown thousands of saved images, each labelled by an expert, and it adjusts millions of internal numbers until its guesses match the labels. It is never told which features to use. It may use the anatomy a sonologist uses, such as the cavum septi pellucidi, the stomach bubble or the femoral diaphysis. It may equally use anything else that differs between labels in that hospital's images: the machine used in a particular clinic, on-screen text, the shape of the scan sector, or calipers placed on certain views (Figure 1).

This behaviour is called shortcut learning [12]. It has been documented in chest radiograph models that recognised the hospital rather than the disease [13,14], skin-cancer models influenced by surgical ink markings [15] and a hip-fracture model that used scanner information [16]. Such a tool scores well on held-out images from its own hospital, where the shortcut persists, and fails where it changes.

## Why Tools Fail on New Machines

**The machine leaves a fingerprint.** In our audit, the make and model of the machine could be identified from general-purpose image features, even within a single view type, with a balanced accuracy of {{E3.models.convnext_tiny.imagenet.within_class_mean|dp=2,ci}}. The training data were unevenly spread across machines: Cramér's V for machine and view was {{E1.cramers_v.trainval.machine_x_class8|dp=2,ci}}. With the anatomy blanked out, a model still identified the view far above chance: balanced accuracy {{E4.modes.nonanat_only.summary.bal_acc_8|dp=2,ci}}, against 0.125 by chance.

**Results at new hospitals.** Figure 2 shows the results. Out of 100 scans from the external sources, a typically built model named {{E13_per100.models.legacy_convnext_tiny.pooled_external.correct|dp=0,ci}} correctly. It declined {{E13_per100.models.legacy_convnext_tiny.pooled_external.declined|dp=0,ci}}, calling the image "not a standard view" when it was one, and gave the wrong anatomy for {{E13_per100.models.legacy_convnext_tiny.pooled_external.wrong_anatomy|dp=1,ci}}. On held-out scans from its own hospital it was correct in {{E13_per100.models.legacy_convnext_tiny.fpdb_test.correct|dp=0,ci}} of 100. Among African centres, correct answers ranged from {{E13_per100.african_by_centre.Ghana.legacy_convnext_tiny.correct|dp=0,ci}} per 100 in Ghana to {{E13_per100.african_by_centre.Algeria.legacy_convnext_tiny.correct|dp=0,ci}} in Algeria, in line with an earlier study of these data [11].

**Two kinds of failure.** Declining is a loud failure that adds work but rarely misleads; naming the wrong anatomy is a silent failure that a busy operator may accept. A single accuracy figure hides this difference, so vendors should report both rates separately.

**Failures are shared across designs.** Six quite different designs largely failed on the same external scans: Fleiss' kappa was {{E8.by_set.pooled_external.fleiss_kappa|dp=2,ci}}, and all six failed on {{E8.by_set.pooled_external.all_wrong_share|pct,ci}} of external scans (exploratory). A newer or larger design does not by itself protect against local failure, because the problem lies in the images.

**Confidence scores are not a safety net.** If answers were accepted only when the model was confident enough to be 95% accurate, the share of new-hospital scans the software could handle alone ranged from {{E13_per100.models.legacy_convnext_tiny.pooled_external.ai_alone_95|dp=0,ci}} per 100 for the typically built model to {{E13_per100.models.b0_convnext_tiny.pooled_external.ai_alone_95|dp=0,ci}} for the same design retrained three times (exploratory and optimistic). Confidence learned in one hospital is not a dependable guide in another.

## What on the Screen Misleads the Software

Saved frames carry more than anatomy: the fan-shaped scan sector, on-screen text, and calipers and dotted traces (Figure 1), all of which differ between machines, hospitals and operators.

**Measurement calipers.** Calipers were detected on {{E12.external_with_markers_by_set.ucl|raw}} United Kingdom and {{E12.external_with_markers_by_set.african|raw}} African test images. Drawing calipers onto otherwise unchanged training-hospital scans changed the answer in {{E12.add.legacy.changed|dp=1,ci}} of 100 scans and turned a correct answer wrong in {{E12.add.legacy.correct_to_wrong|dp=1,ci}} of 100. Removing detected calipers from external scans changed {{E12.remove.legacy.changed|dp=1,ci}} of 100 answers, mostly from wrong to right (exploratory). The effect of calipers alone was therefore small; they are not the main reason for failure. Storing an unannotated frame for analysis remains a sensible habit.

**Cleaning the image first.** We built a freely available cleaning step that finds the scan sector, removes text outside it, paints out detected calipers and presents the sector without distorting its shape (Figure 1). Retraining on cleaned images raised balanced accuracy on new-hospital scans by {{R5_primary.per_backbone.convnext_tiny.b2_vs_b0|ci}} and {{R5_primary.per_backbone.tf_efficientnetv2_s.b2_vs_b0|ci}} in the two designs (pre-registered secondary analysis). It also raised the balanced accuracy of an independent foundation model built for fetal ultrasound, FetalCLIP [17], by {{R5_fm_probe.paired_letterbox_minus_resize.pooled|ci}}. Per 100 scans, cleaning changed declines by {{E13_per100.b2_minus_b0.convnext_tiny.pooled_external.declined|dp=1,ci}} and wrong-anatomy answers by {{E13_per100.b2_minus_b0.convnext_tiny.pooled_external.wrong_anatomy|dp=1,ci}} (Figure 2): fewer refusals, slightly more silent errors, a trade-off clinicians should see. Even after cleaning, both designs tended to fail on the same difficult scans. Cleaning is a sensible minimum, not a guarantee.

## A Common Fix that Made Things Worse

Developers often try to make a model machine-independent by sampling equal numbers of images per machine or by randomly altering image texture. In our audit, balanced sampling lowered accuracy on new-hospital scans in both designs, by {{E9.per_backbone.convnext_tiny.components_vs_b2.b2smp-b2|ci}} and {{E9.per_backbone.tf_efficientnetv2_s.components_vs_b2.b2smp-b2|ci}}, mainly by increasing declines; texture alteration did not help (exploratory). The pre-registered combined recipe helped one design only ({{R5_primary.per_backbone.convnext_tiny.afp_vs_b0|ci}} and {{R5_primary.per_backbone.tf_efficientnetv2_s.afp_vs_b0|ci}}), and that benefit came from cleaning. A claim that a model was "trained to be device-independent" is not evidence that it works on your device.

## Can Heat-map Explanations be Trusted?

Many products overlay a coloured heat map suggesting where the software "looked". Common heat-map methods can produce plausible maps even from models that have learned nothing [18], and often mislocalise abnormalities [19,20]. In a pre-registered test, the share of heat falling on expert-outlined anatomy did not reliably predict a correct answer on new-hospital scans (pre-registered hypothesis supported: {{R5_evaluation.p3b_confirmatory.confirmed}}; Figure 3). A map that looks right is not evidence that the answer is right, and studies with clinician users are needed [21].

## What This Means for Indian Hospitals

India uses a very wide range of machines, from high-end systems to portable and older units. A tool validated on one or two premium machines abroad has, on present evidence, no claim to accuracy on these. The ICMR guideline places responsibility for local validation on the deploying institution as well as the developer [8], and reporting standards ask for external, per-site evidence [22,23]. India-specific obstetric models have been externally validated [24], and AI-assisted point-of-care ultrasound is being studied for underserved settings [25].

Table 1 lists ten questions to ask before adoption. We also recommend a local silent pilot (Table 2): the tool runs on consecutive scans from each machine, its hidden output is compared with the sonologist's label, and thresholds are fixed in advance. Table 3 gives the number of scans needed per machine. A free scoring sheet and summary script turn the pilot into per-machine results with confidence intervals.

View-recognition tools do not determine fetal sex, but ultrasound images and records in India fall under the Pre-Conception and Pre-Natal Diagnostic Techniques (PC-PNDT) Act [26]. A pilot must keep scans de-identified and within the institution, with ethics committee approval where institutional rules require it.

## Take-home Messages for Clinicians

- Published accuracy usually comes from the developer's own hospital; at new hospitals a typically built tool was right in about {{E13_per100.models.legacy_convnext_tiny.pooled_external.correct.point|dp=0}} of 100 scans, against {{E13_per100.models.legacy_convnext_tiny.fpdb_test.correct.point|dp=0}} at home.
- Ask for two numbers: how often the tool declines a correct view (extra work) and how often it names the wrong anatomy (silent error).
- Prefer tools that clean the image before analysis, and ask how they handle calipers and on-screen text.
- A newer or "device-independent" design is not proof of performance on your machine.
- A heat map that looks right does not show that the answer is right.
- Before clinical use, run a silent pilot on your own machines with thresholds fixed in advance.

## Limitations

The audit used public research datasets from Europe and Africa, not Indian hospitals or machines. The external sets are modest in size, and the views available differ between them. The models are research models, not commercial products. Several findings were added after the pre-registered analysis and need confirmation on new data. The caliper detector misses faint calipers and dotted traces. No conclusion here concerns patient outcomes.

## Conclusion

Fetal ultrasound AI tools can perform well where they were built and worse elsewhere, mainly because of the images rather than any one design. Physicians can protect patients by asking vendors for per-machine external results, separate decline and wrong-anatomy rates and a description of image cleaning, and by running a short silent pilot before use. The next step is a prospective, ethics-approved validation across Indian public and private facilities and machine types.
<!-- BODY END -->

## References

1. Chi H, Jung S, Subramanian SV, Kim R. Socioeconomic and geographic inequalities in antenatal and postnatal care components in India, 2016–2021. Sci Rep 2024;14:10221.
2. Fiorentino MC, Villani FP, Di Cosmo M, Frontoni E, Moccia S. A review on deep-learning algorithms for fetal ultrasound-image analysis. Med Image Anal 2023;83:102629.
3. Burgos-Artizzu XP, Coronado-Gutiérrez D, Valenzuela-Alcaraz B, et al. Evaluation of deep convolutional neural networks for automatic classification of common maternal fetal ultrasound planes. Sci Rep 2020;10:10200. Dataset: FETAL_PLANES_DB, Zenodo. doi:10.5281/zenodo.3904280.
4. Baumgartner CF, Kamnitsas K, Matthew J, et al. SonoNet: real-time detection and localisation of fetal standard scan planes in freehand ultrasound. IEEE Trans Med Imaging 2017;36:2204–15.
5. Kerketta A, Balasundaram S. Leveraging artificial intelligence tools to bridge the healthcare gap in rural areas in India. J Assoc Physicians India 2025;73(10):e47–54.
6. Dey AK. Navigating the artificial intelligence revolution: the future of general practice in India. J Assoc Physicians India 2025;73(3):84–5.
7. Taneja D, Fotedar S, Dash P, et al. Beyond traditional models: the impact of machine learning on intensive care unit outcome predictions: a narrative review. J Assoc Physicians India 2025;73(12):84–8.
8. Indian Council of Medical Research. Ethical guidelines for application of artificial intelligence in biomedical research and healthcare. New Delhi: ICMR; 2023.
9. van den Heuvel TLA, de Bruijn D, de Korte CL, van Ginneken B. Automated measurement of fetal head circumference using 2D ultrasound images. PLoS One 2018;13:e0200412.
10. Di Vece C, Mao Z, Avisdris N, et al. A multicentre benchmark dataset for comprehensive landmark-based fetal ultrasound biometry. Sci Rep 2026;16:17405.
11. Sendra-Balcells C, Campello VM, Torrents-Barrena J, et al. Generalisability of fetal ultrasound deep learning models to low-resource imaging settings in five African countries. Sci Rep 2023;13:2728. Dataset: Zenodo. doi:10.5281/zenodo.7540448.
12. Geirhos R, Jacobsen JH, Michaelis C, et al. Shortcut learning in deep neural networks. Nat Mach Intell 2020;2:665–73.
13. Zech JR, Badgeley MA, Liu M, Costa AB, Titano JJ, Oermann EK. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: a cross-sectional study. PLoS Med 2018;15:e1002683.
14. DeGrave AJ, Janizek JD, Lee SI. AI for radiographic COVID-19 detection selects shortcuts over signal. Nat Mach Intell 2021;3:610–9.
15. Winkler JK, Fink C, Toberer F, et al. Association between surgical skin markings in dermoscopic images and diagnostic performance of a deep learning convolutional neural network for melanoma recognition. JAMA Dermatol 2019;155:1135–41.
16. Badgeley MA, Zech JR, Oakden-Rayner L, et al. Deep learning predicts hip fracture using confounding patient and healthcare variables. NPJ Digit Med 2019;2:31.
17. Maani F, Saeed N, Saleem T, et al. FetalCLIP: a visual-language foundation model for fetal ultrasound image analysis [Preprint]. arXiv 2025:2502.14807.
18. Adebayo J, Gilmer J, Muelly M, Goodfellow I, Hardt M, Kim B. Sanity checks for saliency maps. In: Advances in Neural Information Processing Systems 31 (NeurIPS 2018). Red Hook (NY): Curran Associates; 2018. Available from: https://papers.nips.cc/paper/8160-sanity-checks-for-saliency-maps
19. Arun N, Gaw N, Singh P, et al. Assessing the trustworthiness of saliency maps for localizing abnormalities in medical imaging. Radiol Artif Intell 2021;3:e200267.
20. Saporta A, Gui X, Agrawal A, et al. Benchmarking saliency methods for chest X-ray interpretation. Nat Mach Intell 2022;4:867–78.
21. Bashir Z, Lin M, Feragen A, et al. Clinical validation of explainable AI for fetal growth scans through multi-level, cross-institutional prospective end-user evaluation. Sci Rep 2025;15:2074.
22. Tejani AS, Klontzas ME, Gatti AA, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 update. Radiol Artif Intell 2024;6:e240300.
23. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ 2024;385:e078378.
24. Gadekar VP, Damaraju N, Xavier A, et al. Development and external validation of Indian population-specific Garbhini-GA2 model for estimating gestational age in second and third trimesters. Lancet Reg Health Southeast Asia 2024;25:100362.
25. Self A, Chen Q, Desiraju BK, et al. Developing clinical artificial intelligence for obstetric ultrasound to improve access in underserved regions: protocol for a Computer-Assisted Low-Cost Point-of-Care UltraSound (CALOPUS) study. JMIR Res Protoc 2022;11(9):e37374.
26. Government of India. The Pre-Conception and Pre-Natal Diagnostic Techniques (Prohibition of Sex Selection) Act, 1994 (Act No. 57 of 1994), as amended in 2003. New Delhi: Ministry of Law and Justice; 1994.

## Figure Legends

**Figure 1.** What the software sees. Two saved frames from the public African fetal-planes dataset (CC BY 4.0) [11]. (A, D) The frame as stored, with measurement calipers and a dotted trace (A) or on-screen text (D). (B, E) What the cleaning step detects: the scan sector (green outline, kept), on-screen text (blue, removed) and measurement calipers (red, painted out). (C, F) The cleaned image presented to the software, with the sector shape preserved. The dotted trace in (C) is not removed, a known limitation of the cleaning step.

**Figure 2.** Out of 100 fetal scans from hospitals and machines the software never saw. Each dot is one scan. (A) A typically built model: {{E13_per100.models.legacy_convnext_tiny.pooled_external.correct.point|dp=0}} correct, {{E13_per100.models.legacy_convnext_tiny.pooled_external.declined.point|dp=0}} declined and {{E13_per100.models.legacy_convnext_tiny.pooled_external.wrong_anatomy.point|dp=0}} wrong anatomy. (B) The same design trained on cleaned images (average of three training runs): {{E13_per100.models.b2_convnext_tiny.pooled_external.correct.point|dp=0}} correct, {{E13_per100.models.b2_convnext_tiny.pooled_external.declined.point|dp=0}} declined and {{E13_per100.models.b2_convnext_tiny.pooled_external.wrong_anatomy.point|dp=0}} wrong anatomy. Grey, correct view; blue, the software declines ("not a standard view"), which means extra work; orange, the software names the wrong anatomy, a silent error. Counts are rounded so that each panel sums to 100.

**Figure 3.** Heat maps do not show whether the answer is right. Heat maps (Grad-CAM; brighter colours mean more influence on the answer) from one model over expert outlines of the key anatomy (green). Top row, scans from the training hospital: (A) head, correct; (B) abdomen, correct; (C) femur, correct. Bottom row, scans from new hospitals: (D) head, declined; (E) abdomen, correct; (F) femur, declined. Much of the heat in (D) falls on the head although the software declined the scan, while little heat in (C) falls on the femur although the answer was right. Images: FETAL_PLANES_DB [3] and the multicentre landmark benchmark [10] used under their research licences (the benchmark is CC BY-NC-SA 4.0; its HC18 subset follows the HC18 challenge terms [9]).

<!-- PART: table1 -->
## Table 1: Ten questions to ask before adopting a fetal ultrasound artificial intelligence tool

| No. | Question to the vendor or developer | Why it matters (evidence in this review) | A good answer |
|---|---|---|---|
| 1 | Was the tool tested on hospitals and machines not used to build it? | Correct answers fell from {{E13_per100.models.legacy_convnext_tiny.fpdb_test.correct.point|dp=0}} to {{E13_per100.models.legacy_convnext_tiny.pooled_external.correct.point|dp=0}} per 100 scans at new hospitals | Named external sites, with results per site |
| 2 | Are results reported per machine model, including models like ours? | Machines leave a fingerprint the software can use | A table per machine, ideally including our make and model |
| 3 | How often does it decline a true standard view, and how often does it name the wrong anatomy? | Most failures were declines (extra work); a few were silent errors | Both rates reported separately |
| 4 | How does it handle calipers, text and annotations on saved frames? | Calipers and text differ between hospitals and operators | A stated cleaning step, or results on annotated frames |
| 5 | Does a cleaning step remove the screen, text and calipers before analysis? | Cleaning improved accuracy at new hospitals in both retrained designs and in a separate foundation model | Yes, described and testable |
| 6 | What does the confidence score mean on a new machine? | Confidence learned in one hospital did not carry over | Calibration shown on external machines and a stated rule for when to defer |
| 7 | Are heat-map explanations validated? | On-anatomy heat did not predict correct answers | Evidence that maps track correctness, or no claim of reassurance |
| 8 | Was the training data checked for imbalance between machines and views? | The software could partly predict the view from the machine | An audit of machine-by-view counts |
| 9 | Can we run a silent local pilot on our own scans first? | Only local testing shows local performance, as the ICMR guideline expects | Yes, with access to raw outputs |
| 10 | How are data protected (de-identification, storage, PC-PNDT records)? | Legal obligations in India | Written data-handling terms and no export of identifiable scans |

ICMR, Indian Council of Medical Research; PC-PNDT, Pre-Conception and Pre-Natal Diagnostic Techniques Act.

<!-- PART: table2 -->
## Table 2: A local silent pilot in seven steps

| Step | What to do |
|---|---|
| 1. Decide in advance | Write down what is acceptable before starting, for example a lower 95% confidence bound for correct answers of at least 85 per 100 and an upper bound for wrong-anatomy answers below 2 per 100 |
| 2. Choose scans | Consecutive routine examinations from each machine the tool will be used on, one saved frame per view per patient; numbers from Table 3 |
| 3. Run the software silently | Record its output without showing it to the operator |
| 4. Reference label | The sonologist labels each frame's view as usual; a second reader adjudicates disagreements on a sample |
| 5. Score | Mark each frame as correct, declined or wrong anatomy on the free scoring sheet, noting the machine and whether calipers are present |
| 6. Summarise per machine | Calculate results with confidence intervals (free script) and compare them with the thresholds from step 1 |
| 7. Decide and document | Go, go only on some machines, or no-go; repeat after a software update or on a new machine |

The scoring sheet and summary script are freely available (see Data availability statement).

<!-- PART: table3 -->
## Table 3: Scans needed per machine for a silent pilot

| Expected correct answers per 100 scans | Scans for a 95% confidence interval of ±5 points | Scans for a 95% confidence interval of ±3 points |
|---|---|---|
| 80 | {{E14_pilot.precision.80.pm5}} | {{E14_pilot.precision.80.pm3}} |
| 85 | {{E14_pilot.precision.85.pm5}} | {{E14_pilot.precision.85.pm3}} |
| 90 | {{E14_pilot.precision.90.pm5}} | {{E14_pilot.precision.90.pm3}} |
| 95 | {{E14_pilot.precision.95.pm5}} | {{E14_pilot.precision.95.pm3}} |

Wilson score intervals. If no wrong-anatomy answer is seen, {{E14_pilot.zero_events_n.below_5}}, {{E14_pilot.zero_events_n.below_2}} and {{E14_pilot.zero_events_n.below_1}} consecutive error-free scans show, with 95% confidence, that such errors occur in fewer than 5, 2 and 1 per 100 scans, respectively. With 100 error-free scans, the upper 95% confidence bound is {{E14_pilot.zero_events_upper.100|dp=1}} per 100.
