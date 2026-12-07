<!-- PART: main -->
# Will an Artificial Intelligence Fetal Ultrasound Tool Work on Our Machines? A Narrative Review with an Illustrative Audit of Public Datasets

## Abstract

Software that uses artificial intelligence to recognise standard fetal ultrasound views is moving from research into products, with the promise of quality control where trained sonologists are scarce. Most published tools were developed on images from one hospital and a few machines, and physicians in India may be asked to adopt them without evidence that they work on local equipment. This narrative review explains in plain language how such software reads a scan, summarises why it fails on new machines, and illustrates each point with an audit of public datasets from Spain, the Netherlands, the United Kingdom and five African countries. On scans from hospitals it had never seen, a typically built model was correct in {{E13_per100.models.legacy_convnext_tiny.pooled_external.correct.point|dp=0}} of 100 scans, against {{E13_per100.models.legacy_convnext_tiny.fpdb_test.correct.point|dp=0}} of 100 at its own hospital. Most failures were refusals to name a view rather than wrong anatomy, and different designs failed on largely the same scans. Removing on-screen text and measurement calipers before analysis improved accuracy modestly, and heat-map explanations did not show when an answer was right. We provide ten questions to ask a vendor, a seven-step local silent pilot with sample-size tables, and take-home messages for clinicians.

**Keywords:** Deep learning; Ultrasonography, prenatal; Image processing, computer-assisted; Validation study; Quality assurance, health care; India

<!-- BODY START -->
## Introduction

India registers about 25 million births a year [1], and antenatal ultrasound is routine for most pregnant women, yet access is unequal. Of all antenatal care components tracked by the National Family Health Survey, the ultrasound test shows the widest gap between the poorest and richest households, 33.3 percentage points [2]. Community health centres have about one-fifth of the specialists they require and about one-quarter of the obstetricians [3]. Under the Pre-Conception and Pre-Natal Diagnostic Techniques (PC-PNDT) rules, MBBS doctors may perform obstetric ultrasound after six months of training [4]. Many scans are therefore done by doctors with limited experience, on premium, older and portable machines alike.

Artificial intelligence (AI) could help. Software that recognises whether a saved image is a correct standard view, such as the trans-thalamic head plane, can check that an examination is complete and prompt re-acquisition of a poor view. Research groups report accuracies above 90% for such tools [5–7]; Indian groups have built deep-learning models for gestational age and neural tube defects [8,9], and industry models are being trained partly on Indian scans [10]. This journal has discussed AI for rural care, general practice and intensive care [11–13]. Physicians still lack a practical way to judge whether a product works on their own machines.

The Indian Council of Medical Research (ICMR) guideline on AI in healthcare expects tools to be validated locally at each new site, on data independent of the training data [14]. Guidance issued in 2026 by the Central Drugs Standard Control Organization asks makers of AI medical-device software to show that it works across the Indian populations it will serve [15]. Most published accuracy figures come instead from held-out images of the developer's own hospital.

For physicians asked to trust, buy or supervise such tools, this review explains how they read a scan and why they fail at new hospitals, illustrates each failure with public data, and offers checks to run before patient use.

## Methods

**Literature search.** We searched PubMed on 13 November 2026 with six search strings combining fetal ultrasound plane classification, deep learning, external validation, shortcut learning, explainability and India; 376 unique records were screened by title and abstract, and landmark medical imaging papers were added. Targeted searches for Indian evidence followed on 7 December 2026. The search log and evidence table are public (see Data availability statement).

**Illustrative audit.** We re-analysed public, de-identified datasets. Models were trained on FETAL_PLANES_DB, {{E1.n_images}} images from {{E1.n_patients}} patients scanned at one hospital in Barcelona on several machines [6]. They were tested, never trained, on HC18 from the Netherlands ({{R2_existing_models.models.convnext_tiny.external.hc18.n_images}} images) [16], a United Kingdom subset of a multicentre biometry benchmark ({{R2_existing_models.models.convnext_tiny.external.ucl.n_images}} images) [17] and a five-country African set ({{R2_existing_models.models.convnext_tiny.external.african.n_images}} images from Algeria, Egypt, Ghana, Malawi and Uganda) [18]. We evaluated six common network designs trained in the usual way, then retrained two designs three times under different input-preparation recipes. The main comparison of recipes was registered on the Open Science Framework before training; later analyses are labelled exploratory. Every estimate carries a 95% confidence interval (CI) allowing for several images per patient. No data were collected from patients, and no product was evaluated.

## How the Software Reads a Fetal Scan

A view-recognition tool is a deep-learning classifier. During development it is shown thousands of expert-labelled images and adjusts millions of internal numbers until its guesses match the labels. It is never told which features to use. It may use the anatomy a sonologist uses, such as the cavum septi pellucidi, the stomach bubble or the femoral diaphysis, or anything else that differs between labels in that hospital's images: the machine, on-screen text, the shape of the scan sector, or calipers placed on certain views (Figure 1).

This behaviour is called shortcut learning [19]. It has been documented in chest radiograph models that recognised the hospital rather than the disease [20,21], skin-cancer models influenced by surgical ink markings [22] and a hip-fracture model that used scanner information [23]. Such a tool scores well on held-out images from its own hospital, where the shortcut persists, and fails where it changes.

## Why Tools Fail on New Machines

**The machine leaves a fingerprint.** General-purpose image features identified the machine model, even within a single view type, with a balanced accuracy of {{E3.models.convnext_tiny.imagenet.within_class_mean|dp=2,ci}}. The training data were unevenly spread across machines: Cramér's V for machine and view was {{E1.cramers_v.trainval.machine_x_class8|dp=2,ci}}. With the anatomy blanked out, a model still identified the view far above chance: balanced accuracy {{E4.modes.nonanat_only.summary.bal_acc_8|dp=2,ci}}, against 0.125 by chance.

**Results at new hospitals.** Out of 100 scans from the external sources (Figure 2), a typically built model named {{E13_per100.models.legacy_convnext_tiny.pooled_external.correct|dp=0,ci}} correctly. It declined {{E13_per100.models.legacy_convnext_tiny.pooled_external.declined|dp=0,ci}}, calling the image "not a standard view" when it was one, and gave the wrong anatomy for {{E13_per100.models.legacy_convnext_tiny.pooled_external.wrong_anatomy|dp=1,ci}}. On held-out scans from its own hospital it was correct in {{E13_per100.models.legacy_convnext_tiny.fpdb_test.correct|dp=0,ci}} of 100. Among African centres, correct answers ranged from {{E13_per100.african_by_centre.Ghana.legacy_convnext_tiny.correct|dp=0,ci}} per 100 in Ghana to {{E13_per100.african_by_centre.Algeria.legacy_convnext_tiny.correct|dp=0,ci}} in Algeria, in line with an earlier study of these data [18].

**Two kinds of failure.** Declining is a loud failure that adds work but rarely misleads; naming the wrong anatomy is a silent failure that a busy operator may accept. A single accuracy figure hides this difference.

**Failures are shared across designs.** Six different designs largely failed on the same external scans: Fleiss' kappa was {{E8.by_set.pooled_external.fleiss_kappa|dp=2,ci}}, and all six failed on {{E8.by_set.pooled_external.all_wrong_share|pct,ci}} of external scans (exploratory). A newer design does not protect against local failure, because the problem lies in the images.

**Confidence scores are not a safety net.** Accepting only answers confident enough to be 95% accurate, the software could handle alone {{E13_per100.models.legacy_convnext_tiny.pooled_external.ai_alone_95|dp=0,ci}} per 100 new-hospital scans for the typically built model and {{E13_per100.models.b0_convnext_tiny.pooled_external.ai_alone_95|dp=0,ci}} for the same design retrained three times (exploratory and optimistic). Confidence learned in one hospital does not carry over to another.

## What on the Screen Misleads the Software

Saved frames also carry the scan sector, on-screen text, calipers and dotted traces (Figure 1), all differing between machines, hospitals and operators.

**Measurement calipers.** Calipers were detected on {{E12.external_with_markers_by_set.ucl|raw}} United Kingdom and {{E12.external_with_markers_by_set.african|raw}} African test images. Drawing calipers onto training-hospital scans changed the answer in {{E12.add.legacy.changed|dp=1,ci}} of 100 scans and turned a correct answer wrong in {{E12.add.legacy.correct_to_wrong|dp=1,ci}} of 100. Removing detected calipers from external scans changed {{E12.remove.legacy.changed|dp=1,ci}} of 100 answers, mostly from wrong to right (exploratory). Calipers were therefore not the main reason for failure. Storing an unannotated frame for analysis remains a sensible habit.

**Cleaning the image first.** Our freely available cleaning step finds the scan sector, removes text outside it, paints out detected calipers and keeps the sector's shape (Figure 1). Retraining on cleaned images raised balanced accuracy on new-hospital scans by {{R5_primary.per_backbone.convnext_tiny.b2_vs_b0|ci}} and {{R5_primary.per_backbone.tf_efficientnetv2_s.b2_vs_b0|ci}} in the two designs (pre-registered secondary analysis). It also raised the balanced accuracy of an independent foundation model built for fetal ultrasound, FetalCLIP [24], by {{R5_fm_probe.paired_letterbox_minus_resize.pooled|ci}}. Per 100 scans, cleaning changed declines by {{E13_per100.b2_minus_b0.convnext_tiny.pooled_external.declined|dp=1,ci}} and wrong-anatomy answers by {{E13_per100.b2_minus_b0.convnext_tiny.pooled_external.wrong_anatomy|dp=1,ci}} (Figure 2): fewer refusals, slightly more silent errors, a trade-off clinicians should see. Cleaning is a sensible minimum, not a guarantee.

## A Common Fix that Made Things Worse

Developers often sample equal numbers of images per machine or randomly alter image texture to make a model machine-independent. In our audit, balanced sampling lowered accuracy on new-hospital scans in both designs, by {{E9.per_backbone.convnext_tiny.components_vs_b2.b2smp-b2|ci}} and {{E9.per_backbone.tf_efficientnetv2_s.components_vs_b2.b2smp-b2|ci}}, mainly by increasing declines; texture alteration did not help (exploratory). The pre-registered combined recipe helped one design only ({{R5_primary.per_backbone.convnext_tiny.afp_vs_b0|ci}} and {{R5_primary.per_backbone.tf_efficientnetv2_s.afp_vs_b0|ci}}), and that benefit came from cleaning. "Trained to be device-independent" is not evidence that a model works on your device.

## Can Heat-map Explanations be Trusted?

Many products overlay a heat map suggesting where the software "looked". Common methods produce plausible maps even from models that have learned nothing [25] and often mislocalise abnormalities [26,27]. In a pre-registered test, the share of heat falling on expert-outlined anatomy did not reliably predict a correct answer on new-hospital scans (pre-registered hypothesis supported: {{R5_evaluation.p3b_confirmatory.confirmed}}; Figure 3). A map that looks right is not evidence that the answer is right, and studies with clinician users are needed [28].

## Why This Matters for India

The Indian settings where automated view checking is most attractive (district hospitals, community health centres and small private clinics) are also those whose machines, presets and annotation habits differ most from those where tools are built. Every decline adds work for a stretched sonologist, and a wrong-anatomy answer is most dangerous where no senior colleague reviews the images. A tool validated on one or two premium machines abroad has no demonstrated accuracy on Indian machines.

The drop is already visible in Indian data. A deep-learning gestational-age model built in the GARBH-Ini cohort erred by 3.5 days on average in its own test set and by 5.9 days at an external New Delhi centre, and set aside about 4% of internal but 15% of external images as unlike its training data [8]. As in our audit, performance fell at the new site, partly as refusals. Indian obstetric models have been externally validated [29], point-of-care projects plan it [30], and reporting standards require it [31,32].

The ICMR guideline places responsibility for local validation on the deploying institution as well as the developer [14]. Table 1 lists ten questions to ask before adoption. We also recommend a local silent pilot (Table 2): the tool runs on consecutive scans from each machine, its hidden output is compared with the sonologist's label, and thresholds are fixed in advance. Table 3 gives the number of scans needed per machine, and a free scoring sheet and script summarise the results.

View-recognition tools do not determine fetal sex, but ultrasound images and records in India fall under the PC-PNDT Act [33]. A pilot must keep scans de-identified and within the institution, with ethics committee approval where institutional rules require it.

## Take-home Messages for Clinicians

- Published accuracy usually comes from the developer's own hospital; at new hospitals a typically built tool was right in about {{E13_per100.models.legacy_convnext_tiny.pooled_external.correct.point|dp=0}} of 100 scans, against {{E13_per100.models.legacy_convnext_tiny.fpdb_test.correct.point|dp=0}} at home.
- Ask whether the tool was tested on Indian sites and on machines like yours.
- Ask for two numbers: how often the tool declines a correct view (extra work) and how often it names the wrong anatomy (silent error).
- Prefer tools that clean calipers and on-screen text from the image before analysis.
- A newer or "device-independent" design, or a heat map that looks right, is not proof of performance on your machine.
- Before clinical use, run a silent pilot on your own machines with thresholds fixed in advance.

## Limitations

The audit used public research datasets from Europe and Africa, not Indian hospitals or machines. The external sets are modest and cover different views. The models are research models, not commercial products. Several findings were added after the pre-registered analysis and need confirmation on new data. No conclusion here concerns patient outcomes.

## Conclusion

Fetal ultrasound AI tools can perform worse away from where they were built, mainly because of the images rather than the design. Physicians can protect patients by asking vendors for per-machine external results, separate decline and wrong-anatomy rates and a description of image cleaning, and by running a silent pilot before use. The next step is a prospective, ethics-approved validation across Indian public and private facilities and machine types, including district hospitals and portable units.
<!-- BODY END -->

## References

1. Office of the Registrar General, India. Vital statistics of India based on the Civil Registration System 2024. New Delhi: Ministry of Home Affairs; 2026.
2. Chi H, Jung S, Subramanian SV, Kim R. Socioeconomic and geographic inequalities in antenatal and postnatal care components in India, 2016–2021. Sci Rep 2024;14:10221.
3. Ministry of Health and Family Welfare. Health Dynamics of India (Infrastructure and Human Resources) 2022–23. New Delhi: Government of India; 2024.
4. Government of India. The Pre-Conception and Pre-Natal Diagnostic Techniques (Prohibition of Sex Selection) (Six Months Training) Rules, 2014. G.S.R. 14(E), Gazette of India, 9 January 2014.
5. Fiorentino MC, Villani FP, Di Cosmo M, Frontoni E, Moccia S. A review on deep-learning algorithms for fetal ultrasound-image analysis. Med Image Anal 2023;83:102629.
6. Burgos-Artizzu XP, Coronado-Gutiérrez D, Valenzuela-Alcaraz B, et al. Evaluation of deep convolutional neural networks for automatic classification of common maternal fetal ultrasound planes. Sci Rep 2020;10:10200. Dataset: FETAL_PLANES_DB, Zenodo. doi:10.5281/zenodo.3904280.
7. Baumgartner CF, Kamnitsas K, Matthew J, et al. SonoNet: real-time detection and localisation of fetal standard scan planes in freehand ultrasound. IEEE Trans Med Imaging 2017;36:2204–15.
8. Mishra D, Chanian R, Jain R, et al. Accurate gestational age estimation with a deep learning model using ultrasound images to enhance detection of fetal growth restriction and small-for-gestational-age fetuses in late pregnancy: a prospective cohort study. EClinicalMedicine 2026;102:104354.
9. Kumar M, Arora U, Sengupta D, et al. Use of artificial intelligence in recognition of fetal open neural tube defect on prenatal ultrasound. Am J Perinatol 2026;43:56–63.
10. Benson M, Walton S, Hartley T, et al. Fetal gestational age estimation using artificial intelligence on non-targeted ultrasound images and video. NPJ Digit Med 2025;8:700.
11. Kerketta A, Balasundaram S. Leveraging artificial intelligence tools to bridge the healthcare gap in rural areas in India. J Assoc Physicians India 2025;73(10):e47–54.
12. Dey AK. Navigating the artificial intelligence revolution: the future of general practice in India. J Assoc Physicians India 2025;73(3):84–5.
13. Taneja D, Fotedar S, Dash P, et al. Beyond traditional models: the impact of machine learning on intensive care unit outcome predictions: a narrative review. J Assoc Physicians India 2025;73(12):84–8.
14. Indian Council of Medical Research. Ethical guidelines for application of artificial intelligence in biomedical research and healthcare. New Delhi: ICMR; 2023.
15. Central Drugs Standard Control Organization. Guidance document on medical device software (Doc No. CDSCO/MD/GD/MDSW/01/2026). New Delhi: Ministry of Health and Family Welfare; 2026.
16. van den Heuvel TLA, de Bruijn D, de Korte CL, van Ginneken B. Automated measurement of fetal head circumference using 2D ultrasound images. PLoS One 2018;13:e0200412.
17. Di Vece C, Mao Z, Avisdris N, et al. A multicentre benchmark dataset for comprehensive landmark-based fetal ultrasound biometry. Sci Rep 2026;16:17405.
18. Sendra-Balcells C, Campello VM, Torrents-Barrena J, et al. Generalisability of fetal ultrasound deep learning models to low-resource imaging settings in five African countries. Sci Rep 2023;13:2728. Dataset: Zenodo. doi:10.5281/zenodo.7540448.
19. Geirhos R, Jacobsen JH, Michaelis C, et al. Shortcut learning in deep neural networks. Nat Mach Intell 2020;2:665–73.
20. Zech JR, Badgeley MA, Liu M, Costa AB, Titano JJ, Oermann EK. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: a cross-sectional study. PLoS Med 2018;15:e1002683.
21. DeGrave AJ, Janizek JD, Lee SI. AI for radiographic COVID-19 detection selects shortcuts over signal. Nat Mach Intell 2021;3:610–9.
22. Winkler JK, Fink C, Toberer F, et al. Association between surgical skin markings in dermoscopic images and diagnostic performance of a deep learning convolutional neural network for melanoma recognition. JAMA Dermatol 2019;155:1135–41.
23. Badgeley MA, Zech JR, Oakden-Rayner L, et al. Deep learning predicts hip fracture using confounding patient and healthcare variables. NPJ Digit Med 2019;2:31.
24. Maani F, Saeed N, Saleem T, et al. FetalCLIP: a visual-language foundation model for fetal ultrasound image analysis [Preprint]. arXiv 2025:2502.14807.
25. Adebayo J, Gilmer J, Muelly M, Goodfellow I, Hardt M, Kim B. Sanity checks for saliency maps. In: Advances in Neural Information Processing Systems 31 (NeurIPS 2018). Red Hook (NY): Curran Associates; 2018. Available from: https://papers.nips.cc/paper/8160-sanity-checks-for-saliency-maps
26. Arun N, Gaw N, Singh P, et al. Assessing the trustworthiness of saliency maps for localizing abnormalities in medical imaging. Radiol Artif Intell 2021;3:e200267.
27. Saporta A, Gui X, Agrawal A, et al. Benchmarking saliency methods for chest X-ray interpretation. Nat Mach Intell 2022;4:867–78.
28. Bashir Z, Lin M, Feragen A, et al. Clinical validation of explainable AI for fetal growth scans through multi-level, cross-institutional prospective end-user evaluation. Sci Rep 2025;15:2074.
29. Gadekar VP, Damaraju N, Xavier A, et al. Development and external validation of Indian population-specific Garbhini-GA2 model for estimating gestational age in second and third trimesters. Lancet Reg Health Southeast Asia 2024;25:100362.
30. Self A, Chen Q, Desiraju BK, et al. Developing clinical artificial intelligence for obstetric ultrasound to improve access in underserved regions: protocol for a Computer-Assisted Low-Cost Point-of-Care UltraSound (CALOPUS) study. JMIR Res Protoc 2022;11(9):e37374.
31. Tejani AS, Klontzas ME, Gatti AA, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 update. Radiol Artif Intell 2024;6:e240300.
32. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ 2024;385:e078378.
33. Government of India. The Pre-Conception and Pre-Natal Diagnostic Techniques (Prohibition of Sex Selection) Act, 1994 (Act No. 57 of 1994), as amended in 2003. New Delhi: Ministry of Law and Justice; 1994.

## Figure Legends

**Figure 1.** What the software sees. Two saved frames from the public African fetal-planes dataset (CC BY 4.0) [18]. (A, D) The frame as stored, with measurement calipers and a dotted trace (A) or on-screen text (D). (B, E) What the cleaning step detects: the scan sector (green outline, kept), on-screen text (blue, removed) and measurement calipers (red, painted out). (C, F) The cleaned image presented to the software, with the sector shape preserved. The dotted trace in (C) is not removed, a known limitation of the cleaning step.

**Figure 2.** Out of 100 fetal scans from hospitals and machines the software never saw. Each dot is one scan. (A) A typically built model: {{E13_per100.models.legacy_convnext_tiny.pooled_external.correct.point|dp=0}} correct, {{E13_per100.models.legacy_convnext_tiny.pooled_external.declined.point|dp=0}} declined and {{E13_per100.models.legacy_convnext_tiny.pooled_external.wrong_anatomy.point|dp=0}} wrong anatomy. (B) The same design trained on cleaned images (average of three training runs): {{E13_per100.models.b2_convnext_tiny.pooled_external.correct.point|dp=0}} correct, {{E13_per100.models.b2_convnext_tiny.pooled_external.declined.point|dp=0}} declined and {{E13_per100.models.b2_convnext_tiny.pooled_external.wrong_anatomy.point|dp=0}} wrong anatomy. Grey, correct view; blue, the software declines ("not a standard view"), which means extra work; orange, the software names the wrong anatomy, a silent error. Counts are rounded so that each panel sums to 100.

**Figure 3.** Heat maps do not show whether the answer is right. Heat maps (Grad-CAM; brighter colours mean more influence on the answer) from one model over expert outlines of the key anatomy (green). Top row, scans from the training hospital: (A) head, correct; (B) abdomen, correct; (C) femur, correct. Bottom row, scans from new hospitals: (D) head, declined; (E) abdomen, correct; (F) femur, declined. Much of the heat in (D) falls on the head although the software declined the scan, while little heat in (C) falls on the femur although the answer was right. Images: FETAL_PLANES_DB [6] and the multicentre landmark benchmark [17] used under their research licences (the benchmark is CC BY-NC-SA 4.0; its HC18 subset follows the HC18 challenge terms [16]).

<!-- PART: table1 -->
## Table 1: Ten questions to ask before adopting a fetal ultrasound artificial intelligence tool

| No. | Question to the vendor or developer | Why it matters (evidence in this review) | A good answer |
|---|---|---|---|
| 1 | Was the tool tested on hospitals and machines not used to build it? | Correct answers fell from {{E13_per100.models.legacy_convnext_tiny.fpdb_test.correct.point|dp=0}} to {{E13_per100.models.legacy_convnext_tiny.pooled_external.correct.point|dp=0}} per 100 scans at new hospitals | Named external sites, including Indian ones, with results per site |
| 2 | Are results reported per machine model, including models like ours? | Machines leave a fingerprint the software can use | A table per machine, ideally including our make and model |
| 3 | How often does it decline a true standard view, and how often does it name the wrong anatomy? | Most failures were declines (extra work); a few were silent errors | Both rates reported separately |
| 4 | How does it handle calipers, text and annotations on saved frames? | Calipers and text differ between hospitals and operators | A stated cleaning step, or results on annotated frames |
| 5 | Does a cleaning step remove the screen, text and calipers before analysis? | Cleaning improved accuracy at new hospitals in both retrained designs and in a separate foundation model | Yes, described and testable |
| 6 | What does the confidence score mean on a new machine? | Confidence learned in one hospital did not carry over | Calibration shown on external machines and a stated rule for when to defer |
| 7 | Are heat-map explanations validated? | On-anatomy heat did not predict correct answers | Evidence that maps track correctness, or no claim of reassurance |
| 8 | Was the training data checked for imbalance between machines and views? | The software could partly predict the view from the machine | An audit of machine-by-view counts |
| 9 | Can we run a silent local pilot on our own scans first? | Only local testing shows local performance, as the ICMR guideline expects | Yes, with access to raw outputs |
| 10 | Is it licensed as medical-device software, and how are data protected (de-identification, storage, PC-PNDT records)? | Legal obligations in India | A CDSCO licence, written data-handling terms and no export of identifiable scans |

CDSCO, Central Drugs Standard Control Organization; ICMR, Indian Council of Medical Research; PC-PNDT, Pre-Conception and Pre-Natal Diagnostic Techniques Act.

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
