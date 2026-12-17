<!-- PART: main -->
# Will an Artificial Intelligence Fetal Ultrasound Tool Work on Our Machines? A Narrative Review for Critical Care Physicians with an Illustrative Audit of Public Datasets

## Abstract

Physicians in critical care and medical intensive care units increasingly perform bedside ultrasound, including in pregnant women, in whom a quick fetal assessment can inform urgent decisions. Software that uses artificial intelligence to check whether a saved fetal image shows the correct standard view, for example before the head or femur is measured, could support physicians who are not trained sonologists. Most such tools were built on images from one hospital and a few machines. This narrative review explains why such software can fail on unfamiliar machines, illustrated with a re-analysis of public datasets from Spain, the Netherlands, the United Kingdom and five African countries. On scans from hospitals it had never seen, a typically built model was correct in {{E13_per100.models.legacy_convnext_tiny.pooled_external.correct.point|dp=0}} of 100 scans, against {{E13_per100.models.legacy_convnext_tiny.fpdb_test.correct.point|dp=0}} of 100 at its own hospital. Most failures were refusals to name a view, which add work; a few were wrong answers that could pass unnoticed. Removing on-screen text and measurement markers helped modestly, and heat-map explanations did not show when an answer was right. We offer ten questions to ask a vendor and a seven-step local trial to run before patient use.

**Keywords:** Deep learning; Ultrasonography, prenatal; Point-of-care systems; Intensive care units; Pregnancy complications; Validation study; India

<!-- BODY START -->
## Introduction

Pregnant and recently delivered women are regular intensive care patients in India. A systematic review led from India estimated that 2.8% of deliveries in low- and middle-income countries need intensive care, against 0.4% in high-income countries; in an Indian tertiary unit, common reasons were severe pre-eclampsia, eclampsia, HELLP syndrome and haemorrhage, and mortality was 17.8%.[1,2] Many are managed in the medical intensive care unit (MICU) or critical care unit (CCU) by physicians.

These physicians now use point-of-care ultrasound at the bedside, and in pregnant patients the same machine is used to confirm fetal heart activity, estimate gestational age and locate the placenta.[3,4] Gestational age depends on measuring the head, abdomen or femur in the correct standard view, a skill many intensivists have not been trained in.

Artificial intelligence (AI) software that recognises whether a saved image shows the correct standard view, such as the trans-thalamic plane for head measurement, can tell the physician whether the image is right before measuring. Research tools report accuracies above 90%; similar software guides nurses without echocardiography experience to acquire diagnostic cardiac images; and fetal models have been built in India or trained partly on Indian scans.[5-11] This journal has discussed AI in intensive care and rural care.[12,13]

The Indian Council of Medical Research (ICMR) guideline expects AI tools to be validated at each new site, and 2026 Central Drugs Standard Control Organization guidance asks makers to show that software works across Indian populations.[14,15] Yet published accuracy usually comes from the developer's own hospital and obstetric machines, not the portable units used in intensive care.

This review, written for physicians who scan in the MICU and CCU or are asked to buy or supervise such software, explains why it can fail on unfamiliar machines, illustrates each point with public data and offers checks before patient use.

## Methods

**Literature search.** On 13 November 2026 we searched PubMed with six strings combining fetal ultrasound view classification, deep learning, external validation, shortcut learning, explainability and India, and screened 376 records by title and abstract; targeted searches for Indian and critical care evidence followed in December 2026 (search log public; see Data availability statement).

**Illustrative audit.** Models were trained on the public, de-identified FETAL_PLANES_DB, {{E1.n_images}} images from {{E1.n_patients}} patients scanned at one hospital in Barcelona, and tested, never trained, on HC18 from the Netherlands ({{R2_existing_models.models.convnext_tiny.external.hc18.n_images}} images), a United Kingdom benchmark subset ({{R2_existing_models.models.convnext_tiny.external.ucl.n_images}} images) and a five-country African set ({{R2_existing_models.models.convnext_tiny.external.african.n_images}} images).[6,16-18] The external sets label only the body part, so answers were scored at that level. "Not a standard view" is one of the software's possible answers; we call it a decline when the image was a standard view, and count a wrong-anatomy answer when the software named a different body part. We tested six common model designs and retrained two of them, three times each, with different image preparation; the main comparison was pre-registered (Open Science Framework), and later analyses are labelled exploratory. Every estimate carries a 95% confidence interval (CI) that allows for several images per patient. Technical details are in the Supplementary Appendix.

## How the Software Reads a Fetal Scan

The software is a pattern-recognition program, a deep-learning model. During development it is shown thousands of expert-labelled images and adjusts itself until its answers match the labels. Nobody tells it which features to use. It may learn the anatomy a sonologist uses, such as the cavum septi pellucidi, stomach bubble or femoral shaft, or anything else that differs between labels in that hospital's images: the machine, on-screen text, the shape of the scan sector, or calipers placed on certain views (Figure 1).

This is called shortcut learning.[19] Chest radiograph models have recognised the hospital rather than the disease, skin-cancer models were swayed by surgical ink markings and a hip-fracture model used scanner information.[20-23] Such a tool scores well at its own hospital and fails where the shortcut changes.

View recognition answers only one question: does this image show the intended view? It does not judge tilt, magnification, shadowing, measurement accuracy or fetal well-being. The physician remains responsible for the image and the measurement.

## What the Literature Shows

A review of 153 fetal ultrasound deep-learning studies lists translation into clinical practice as an open challenge.[5] Tested elsewhere, tools do worse. A classifier trained in Spain needed re-tuning with local images to perform well in five African centres.[18] An Indian gestational-age model erred by 3.5 days on average internally but by 5.9 days at an external New Delhi centre, and set aside 4% of internal but 15% of external images as unfamiliar.[9] Externally validated Indian obstetric models exist, bedside projects for underserved areas plan validation, and reporting standards require it.[24-27] Heat-map explanations have rarely been tested with clinicians.[28]

## What Happened at New Hospitals in Our Audit

**The machine leaves a fingerprint.** Image features identified the machine that took a scan almost perfectly (balanced accuracy, the average accuracy across machines, {{E3.models.convnext_tiny.imagenet.within_class_mean|dp=2,ci}}), and with the fetus blanked out a model still named the view well above chance ({{E4.modes.nonanat_only.summary.bal_acc_8|dp=2,ci}}, against 0.125 by guessing).

**Results at new hospitals.** Out of 100 external scans (Figure 2), a typically built model named {{E13_per100.models.legacy_convnext_tiny.pooled_external.correct|dp=0,ci}} correctly, declined {{E13_per100.models.legacy_convnext_tiny.pooled_external.declined|dp=0,ci}} and gave the wrong anatomy for {{E13_per100.models.legacy_convnext_tiny.pooled_external.wrong_anatomy|dp=1,ci}}. At its own hospital it was correct in {{E13_per100.models.legacy_convnext_tiny.fpdb_test.correct|dp=0,ci}}. Results varied widely between African centres (Supplementary Appendix). A decline is a loud failure that adds work; a wrong-anatomy answer is a silent failure a busy physician may accept, leading to measurement of the wrong structure.

**Failures are shared.** All six designs failed on the same {{E8.by_set.pooled_external.all_wrong_share|pct,ci}} of external scans (exploratory): the problem lies in the images, so a newer design does not protect.

**Confidence scores are not a safety net.** Accepting only answers confident enough to be right 95% of the time, the typically built model could have handled {{E13_per100.models.legacy_convnext_tiny.pooled_external.ai_alone_95|dp=0,ci}} per 100 new-hospital scans alone. Its single most confident answer was wrong, so no safe cut-off existed; the interval is wide because this all-or-nothing measure found a cut-off in some resamples that left that patient out (exploratory).

## What on the Screen Misleads the Software

**Measurement calipers.** Drawing calipers onto training-hospital scans turned a correct answer wrong in {{E12.add.legacy.correct_to_wrong|dp=1,ci}} of 100, and removing them from external scans changed {{E12.remove.legacy.changed|dp=1,ci}} of 100 answers, mostly to correct (exploratory). Calipers were not the main cause of failure, though saving an unannotated frame is sensible.

**Cleaning the image first.** Our free cleaning step finds the scan sector, removes text outside it and paints out calipers (Figure 1). Retraining on cleaned images improved results at new hospitals in both designs (pre-registered), and cleaning also helped a separately built fetal ultrasound model.[29] Per 100 scans, cleaning added {{E13_per100.b2_minus_b0.convnext_tiny.pooled_external.correct|dp=1,ci}} correct answers, changed declines by {{E13_per100.b2_minus_b0.convnext_tiny.pooled_external.declined|dp=1,ci}} and wrong-anatomy answers by {{E13_per100.b2_minus_b0.convnext_tiny.pooled_external.wrong_anatomy|dp=1,ci}} (Figure 2). Cleaning can miss markings, such as the dotted trace in Figure 1C, and may blur an anatomical edge where a caliper sat on it.

**Weighing the trade-off.** A decline costs a second look; a trusted wrong-anatomy answer can produce a wrong gestational age. At the bedside, judge a tool first by its wrong-anatomy rate against a ceiling fixed in advance (Table 2), and accept more declines if needed.

**A common fix that did not help.** Equal sampling of images per machine and random texture alteration, common ways to make a model "device-independent", did not help. Balanced sampling lowered accuracy at new hospitals in both designs, mainly through more declines (exploratory), and the pre-registered combined recipe helped one design only, through cleaning. "Device-independent" is a claim to test, not evidence.

## Can Heat-map Explanations be Trusted?

Many products overlay a coloured heat map showing where the software "looked". Common methods produce convincing maps even from models that have learned nothing and often mislocalise abnormalities.[30-32] In our pre-registered test, heat on expert-outlined anatomy did not reliably predict a correct answer at new hospitals (Figure 3). A map that looks right does not mean the answer is right.

## What This Means for the Intensive Care Unit

Bedside machines in Indian MICUs and CCUs, often portable with general presets, may differ from development machines more than any external set here. Declines add work for a busy physician, and a wrong-anatomy answer is most dangerous at night, when no sonologist reviews the images.

The ICMR guideline makes the deploying institution, as well as the developer, responsible for local validation.[14] Table 1 lists ten questions for vendors. Table 2 describes a local silent pilot: the software runs on consecutive scans from each machine, its output is recorded but not shown, and it is compared with an experienced sonologist's or obstetrician's label against thresholds fixed in advance. Table 3 gives the scans needed per machine; as pregnant patients are few in intensive care, antenatal scans from the same machine model may be added.

View-recognition tools do not determine fetal sex, but ultrasound images and records of pregnant women fall under the Pre-Conception and Pre-Natal Diagnostic Techniques (PC-PNDT) Act.[33] Pilot scans must stay de-identified and within the institution, with ethics approval where required.

## Take-home Messages for Physicians

- At new hospitals a typically built tool was right in about {{E13_per100.models.legacy_convnext_tiny.pooled_external.correct.point|dp=0}} of 100 scans, against {{E13_per100.models.legacy_convnext_tiny.fpdb_test.correct.point|dp=0}} at home.
- View recognition checks the view, not the measurement or the fetus.
- Ask for results on Indian sites and bedside machines like yours, with declines (extra work) and wrong-anatomy answers (silent errors) reported separately.
- A newer design, a confident answer or a convincing heat map is not proof of performance on your machine.
- Before clinical use, run a silent pilot with thresholds fixed in advance.

## Limitations

The audit used public research datasets from Europe and Africa, not Indian hospitals. Its scans were routine antenatal images taken by trained operators on obstetric machines; performance on bedside scans by intensivists is unknown and may be lower. The external sets are modest and cover different views. The models are research models, not products. Several findings were added after the pre-registered analysis and need confirmation. No conclusion concerns patient outcomes.

## Conclusion

Fetal ultrasound AI tools can perform worse away from where they were built, mainly because of the images rather than the design. Physicians in the MICU and CCU can protect patients by asking vendors for per-machine external results and separate decline and wrong-anatomy rates, and by running a silent pilot. The next step is prospective, ethics-approved validation on bedside machines in Indian intensive care units.
<!-- BODY END -->

## References

1. Tripathy S, Singh N, Panda A, Nayak S, Bodra NJ, Ahmad SR, Parida M, Sarkar M, Sarkar S. Critical care admissions and outcomes in pregnant and postpartum women: a systematic review. Intensive Care Med. 2024 Dec;50(12):1983-1993. doi: 10.1007/s00134-024-07682-3. Epub 2024 Oct 28. PMID: 39466378.
2. Joseph CM, Bhatia G, Abraham V, Dhar T. Obstetric admissions to tertiary level intensive care unit - Prevalence, clinical characteristics and outcomes. Indian J Anaesth. 2018 Dec;62(12):940-944. doi: 10.4103/ija.IJA_537_18. PMID: 30636794; PMCID: PMC6299771.
3. Blanco P, Abdo-Cuza A. Point-of-care ultrasound in the critically ill pregnant or postpartum patient: what every intensivist should know. Intensive Care Med. 2019 Aug;45(8):1123-1126. doi: 10.1007/s00134-019-05682-2. Epub 2019 Jul 3. PMID: 31270577.
4. Lammers S, Dolin CD. Point-of-Care Ultrasonography in the Intensive Care Unit for the Obstetric Patient. AACN Adv Crit Care. 2023 Sep 15;34(3):207-215. doi: 10.4037/aacnacc2023934. PMID: 37644634.
5. Fiorentino MC, Villani FP, Di Cosmo M, Frontoni E, Moccia S. A review on deep-learning algorithms for fetal ultrasound-image analysis. Med Image Anal. 2023 Jan;83:102629. doi: 10.1016/j.media.2022.102629. Epub 2022 Oct 14. PMID: 36308861.
6. Burgos-Artizzu XP, Coronado-Gutiérrez D, Valenzuela-Alcaraz B, Bonet-Carne E, Eixarch E, Crispi F, Gratacós E. Evaluation of deep convolutional neural networks for automatic classification of common maternal fetal ultrasound planes. Sci Rep. 2020 Jun 23;10(1):10200. doi: 10.1038/s41598-020-67076-5. Erratum in: Sci Rep. 2022 Jan 31;12(1):1950. doi: 10.1038/s41598-022-06173-z. PMID: 32576905; PMCID: PMC7311420.
7. Baumgartner CF, Kamnitsas K, Matthew J, Fletcher TP, Smith S, Koch LM, Kainz B, Rueckert D. SonoNet: Real-Time Detection and Localisation of Fetal Standard Scan Planes in Freehand Ultrasound. IEEE Trans Med Imaging. 2017 Nov;36(11):2204-2215. doi: 10.1109/TMI.2017.2712367. Epub 2017 Jul 11. PMID: 28708546; PMCID: PMC6051487.
8. Narang A, Bae R, Hong H, Thomas Y, Surette S, Cadieu C, Chaudhry A, Martin RP, McCarthy PM, Rubenson DS, Goldstein S, Little SH, Lang RM, Weissman NJ, Thomas JD. Utility of a Deep-Learning Algorithm to Guide Novices to Acquire Echocardiograms for Limited Diagnostic Use. JAMA Cardiol. 2021 Jun 1;6(6):624-632. doi: 10.1001/jamacardio.2021.0185. PMID: 33599681; PMCID: PMC8204203.
9. Mishra D, Chanian R, Jain R, Chandramohan V, Sharma N, Gosain M, Chandra Mouli Natchu U, Khurana A, Chowdhury R, Taneja S, Dhabhai N, Wadhwa N, Noble JA, Thiruvengadam R, Desiraju BK, Bhatnagar S; GARBH-Ini study group. Accurate gestational age estimation with a deep learning model using ultrasound images to enhance detection of fetal growth restriction and small-for-gestational-age fetuses in late pregnancy: a prospective cohort study. EClinicalMedicine. 2026 Nov 26;102:104354. doi: 10.1016/j.eclinm.2026.104354. PMID: 43140406; PMCID: PMC13833528.
10. Kumar M, Arora U, Sengupta D, Nain S, Meena D, Yadav R, Perez M. Use of Artificial Intelligence in Recognition of Fetal Open Neural Tube Defect on Prenatal Ultrasound. Am J Perinatol. 2026 Jan;43(1):56-63. doi: 10.1055/a-2589-3554. Epub 2025 Apr 16. PMID: 40239713.
11. Benson M, Walton S, Hartley T, Meagher S, Seshadri S, Sleep N, Papageorghiou AT. Fetal gestational age estimation using artificial intelligence on non-targeted ultrasound images and video. NPJ Digit Med. 2025 Nov 20;8(1):700. doi: 10.1038/s41746-025-02024-z. PMID: 41266569; PMCID: PMC12635104.
12. Taneja D, Fotedar S, Dash P, Pandey A, Taneja S, Desai AA, Goyal V. Beyond Traditional Models-The Impact of Machine Learning on Intensive Care Unit Outcome Predictions: A Narrative Review. J Assoc Physicians India. 2025 Dec;73(12):84-88. doi: 10.59556/japi.73.1260. PMID: 41391090.
13. Kerketta A, Balasundaram S. Leveraging Artificial Intelligence Tools to Bridge the Healthcare Gap in Rural Areas in India. J Assoc Physicians India. 2025 Oct;73(10):e47-e54. doi: 10.59556/japi.73.1186. PMID: 41100337.
14. Indian Council of Medical Research. Ethical guidelines for application of artificial intelligence in biomedical research and healthcare [Internet]. New Delhi: Indian Council of Medical Research; 2023 [cited 2026 Dec 17]. ISBN: 978-93-5811-343-3. Available from: https://www.icmr.gov.in/icmrobject/custom_data/pdf/Ethical-guidelines/Ethical_Guidelines_AI_Healthcare_2023.pdf
15. Central Drugs Standard Control Organization (Medical Devices & IVD Division). Guidance document on medical device software. Doc No.: CDSCO/MD/GD/MDSW/01/2026 [Internet]. New Delhi: Central Drugs Standard Control Organization, Ministry of Health and Family Welfare, Government of India; 2026 [cited 2026 Dec 17]. Available from: https://www.cdsco.gov.in/opencms/export/sites/CDSCO_WEB/Pdf-documents/Guidance-document-on-Medical-Device-Software-under-MDR-2017.pdf
16. van den Heuvel TLA, de Bruijn D, de Korte CL, Ginneken BV. Automated measurement of fetal head circumference using 2D ultrasound images. PLoS One. 2018 Aug 23;13(8):e0200412. doi: 10.1371/journal.pone.0200412. PMID: 30138319; PMCID: PMC6107118.
17. Di Vece C, Mao Z, Avisdris N, Dromey B, Napolitano R, Ben Bashat D, Vasconcelos F, Stoyanov D, Joskowicz L, Bano S. A multicentre benchmark dataset for comprehensive landmark-based fetal ultrasound biometry. Sci Rep. 2026 Apr 14;16(1):17405. doi: 10.1038/s41598-026-47854-3. PMID: 41981094; PMCID: PMC13237054.
18. Sendra-Balcells C, Campello VM, Torrents-Barrena J, Ahmed YA, Elattar M, Ohene-Botwe B, Nyangulu P, Stones W, Ammar M, Benamer LN, Kisembo HN, Sereke SG, Wanyonyi SZ, Temmerman M, Gratacós E, Bonet E, Eixarch E, Mikolaj K, Tolsgaard MG, Lekadir K. Generalisability of fetal ultrasound deep learning models to low-resource imaging settings in five African countries. Sci Rep. 2023 Feb 15;13(1):2728. doi: 10.1038/s41598-023-29490-3. Erratum in: Sci Rep. 2023 Feb 28;13(1):3410. doi: 10.1038/s41598-023-30540-z. PMID: 36792642; PMCID: PMC9932015.
19. Geirhos R, Jacobsen JH, Michaelis C, Zemel R, Brendel W, Bethge M, Wichmann FA. Shortcut learning in deep neural networks. Nat Mach Intell. 2020 Nov;2(11):665-673. doi: 10.1038/s42256-020-00257-z. Epub 2020 Nov 10.
20. Zech JR, Badgeley MA, Liu M, Costa AB, Titano JJ, Oermann EK. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study. PLoS Med. 2018 Nov 6;15(11):e1002683. doi: 10.1371/journal.pmed.1002683. PMID: 30399157; PMCID: PMC6219764.
21. DeGrave AJ, Janizek JD, Lee SI. AI for radiographic COVID-19 detection selects shortcuts over signal. Nat Mach Intell. 2021 Jul;3(7):610-619. doi: 10.1038/s42256-021-00338-7. Epub 2021 May 31.
22. Winkler JK, Fink C, Toberer F, Enk A, Deinlein T, Hofmann-Wellenhof R, Thomas L, Lallas A, Blum A, Stolz W, Haenssle HA. Association Between Surgical Skin Markings in Dermoscopic Images and Diagnostic Performance of a Deep Learning Convolutional Neural Network for Melanoma Recognition. JAMA Dermatol. 2019 Oct 1;155(10):1135-1141. doi: 10.1001/jamadermatol.2019.1735. PMID: 31411641; PMCID: PMC6694463.
23. Badgeley MA, Zech JR, Oakden-Rayner L, Glicksberg BS, Liu M, Gale W, McConnell MV, Percha B, Snyder TM, Dudley JT. Deep learning predicts hip fracture using confounding patient and healthcare variables. NPJ Digit Med. 2019 Apr 30;2:31. doi: 10.1038/s41746-019-0105-1. PMID: 31304378; PMCID: PMC6550136.
24. Gadekar VP, Damaraju N, Xavier A, Thakur SB, Vijayram R, Desiraju BK, Misra S; GARBH-Ini Study Group; Wadhwa N, Khurana A, Rathore S, Abraham A, Rengaswamy R, Benjamin S, Cherian AG, Bhatnagar S, Thiruvengadam R, Sinha H. Development and external validation of Indian population-specific Garbhini-GA2 model for estimating gestational age in second and third trimesters. Lancet Reg Health Southeast Asia. 2024 Feb 25;25:100362. doi: 10.1016/j.lansea.2024.100362. PMID: 39021476; PMCID: PMC467080.
25. Self A, Chen Q, Desiraju BK, Dhariwal S, Gleed AD, Mishra D, Thiruvengadam R, Chandramohan V, Craik R, Wilden E, Khurana A; CALOPUS Study Group; Bhatnagar S, Papageorghiou AT, Noble JA. Developing Clinical Artificial Intelligence for Obstetric Ultrasound to Improve Access in Underserved Regions: Protocol for a Computer-Assisted Low-Cost Point-of-Care UltraSound (CALOPUS) Study. JMIR Res Protoc. 2022 Sep 1;11(9):e37374. doi: 10.2196/37374. PMID: 36048518; PMCID: PMC9478819.
26. Tejani AS, Klontzas ME, Gatti AA, Mongan JT, Moy L, Park SH, Kahn CE Jr; CLAIM 2024 Update Panel. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. Radiol Artif Intell. 2024 Jul;6(4):e240300. doi: 10.1148/ryai.240300. PMID: 38809149; PMCID: PMC11304031.
27. Collins GS, Moons KGM, Dhiman P, Riley RD, Beam AL, Van Calster B, Ghassemi M, Liu X, Reitsma JB, van Smeden M, Boulesteix AL, Camaradou JC, Celi LA, Denaxas S, Denniston AK, Glocker B, Golub RM, Harvey H, Heinze G, Hoffman MM, Kengne AP, Lam E, Lee N, Loder EW, Maier-Hein L, Mateen BA, McCradden MD, Oakden-Rayner L, Ordish J, Parnell R, Rose S, Singh K, Wynants L, Logullo P. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024 Apr 16;385:e078378. doi: 10.1136/bmj-2023-078378. Erratum in: BMJ. 2024 Apr 18;385:q902. doi: 10.1136/bmj.q902. PMID: 38626948; PMCID: PMC11019967.
28. Bashir Z, Lin M, Feragen A, Mikolaj K, Taksøe-Vester C, Christensen AN, Svendsen MBS, Fabricius MH, Andreasen L, Nielsen M, Tolsgaard MG. Clinical validation of explainable AI for fetal growth scans through multi-level, cross-institutional prospective end-user evaluation. Sci Rep. 2025 Jan 15;15(1):2074. doi: 10.1038/s41598-025-86536-4. PMID: 39820804; PMCID: PMC11739376.
29. Maani F, Saeed N, Saleem TJ, Farooq Z, Alasmawi H, Diehl W, Mohammad A, Waring G, Valappil S, Bricker L, Yaqub M. FetalCLIP: a visual-language foundation model for fetal ultrasound image analysis. NPJ Digit Med. 2026 Jun 20;9(1):767. doi: 10.1038/s41746-026-02907-9. PMID: 42321373; PMCID: PMC13642926.
30. Adebayo J, Gilmer J, Muelly M, Goodfellow I, Hardt M, Kim B. Sanity checks for saliency maps. In: Bengio S, Wallach H, Larochelle H, Grauman K, Cesa-Bianchi N, Garnett R, editors. Advances in Neural Information Processing Systems 31 (NeurIPS 2018) [Internet]. Red Hook (NY): Curran Associates, Inc.; 2018 [cited 2026 Dec 17]. Available from: https://proceedings.neurips.cc/paper_files/paper/2018/file/294a8ed24b1ad22ec2e7efea049b8737-Paper.pdf
31. Arun N, Gaw N, Singh P, Chang K, Aggarwal M, Chen B, Hoebel K, Gupta S, Patel J, Gidwani M, Adebayo J, Li MD, Kalpathy-Cramer J. Assessing the Trustworthiness of Saliency Maps for Localizing Abnormalities in Medical Imaging. Radiol Artif Intell. 2021 Oct 6;3(6):e200267. doi: 10.1148/ryai.2021200267. PMID: 34870212; PMCID: PMC8637231.
32. Saporta A, Gui X, Agrawal A, Pareek A, Truong SQH, Nguyen CDT, Ngo VD, Seekins J, Blankenberg FG, Ng AY, Lungren MP, Rajpurkar P. Benchmarking saliency methods for chest X-ray interpretation. Nat Mach Intell. 2022 Oct;4(10):867-878. doi: 10.1038/s42256-022-00536-x. Epub 2022 Oct 10.
33. The Pre-conception and Pre-natal Diagnostic Techniques (Prohibition of Sex Selection) Act, 1994 (Act No. 57 of 1994) [Internet]. New Delhi: Legislative Department, Ministry of Law and Justice, Government of India; 1994 [cited 2026 Dec 17]. Available from: https://www.indiacode.nic.in/handle/123456789/1937

## Figure Legends

**Figure 1.** What the software sees. Two saved frames from the public African fetal ultrasound dataset (CC BY 4.0).[18] (A, D) The frame as stored, with measurement calipers and a dotted trace (A) or on-screen text (D). (B, E) What the cleaning step detects: the scan sector (green outline, kept), on-screen text (blue, removed) and measurement calipers (red, painted out). (C, F) The cleaned image given to the software, with the sector shape kept. The dotted trace in (C) is not removed, a known limitation of the cleaning step.

**Figure 2.** Out of 100 fetal scans from hospitals and machines the software never saw. Each dot is one scan. (A) A typically built model: {{E13_per100.models.legacy_convnext_tiny.pooled_external.correct.point|dp=0}} correct, {{E13_per100.models.legacy_convnext_tiny.pooled_external.declined.point|dp=0}} declined and {{E13_per100.models.legacy_convnext_tiny.pooled_external.wrong_anatomy.point|dp=0}} wrong anatomy ({{E13_per100.models.legacy_convnext_tiny.pooled_external.wrong_anatomy.point|dp=1}} before rounding, as given in the text). (B) The same design trained on cleaned images (average of three training runs): {{E13_per100.models.b2_convnext_tiny.pooled_external.correct.point|dp=0}} correct, {{E13_per100.models.b2_convnext_tiny.pooled_external.declined.point|dp=0}} declined and {{E13_per100.models.b2_convnext_tiny.pooled_external.wrong_anatomy.point|dp=0}} wrong anatomy. Grey, correct view; blue, the software declines ("not a standard view"), which means extra work; orange, the software names the wrong anatomy, a silent error. Counts are rounded so that each panel sums to 100.

**Figure 3.** Heat maps do not show whether the answer is right. Heat maps (brighter colours mean more influence on the answer) from one model, over expert outlines of the key anatomy (green). Top row, scans from the training hospital: (A) head, correct; (B) abdomen, correct; (C) femur, correct. Bottom row, scans from new hospitals: (D) head, declined; (E) abdomen, correct; (F) femur, declined. Much of the heat in (D) falls on the head although the software declined the scan, while little heat in (C) falls on the femur although the answer was right. Images: FETAL_PLANES_DB and the multicentre landmark benchmark used under their research licences (the benchmark is CC BY-NC-SA 4.0; its HC18 subset follows the HC18 challenge terms).[6,16,17]

<!-- PART: table1 -->
## Table 1: Ten questions to ask before adopting a fetal ultrasound artificial intelligence tool

| No. | Question to the vendor or developer | Why it matters (evidence in this review) | A good answer |
|---|---|---|---|
| 1 | Was the tool tested at hospitals and on machines not used to build it? | Correct answers fell from {{E13_per100.models.legacy_convnext_tiny.fpdb_test.correct.point|dp=0}} to {{E13_per100.models.legacy_convnext_tiny.pooled_external.correct.point|dp=0}} per 100 scans at new hospitals | Named external sites, including Indian ones, with results per site |
| 2 | Are results reported per machine model, including portable bedside machines like ours? | Machines leave a fingerprint the software can use | A table per machine, ideally including our make and model |
| 3 | How often does it decline a true standard view, and how often does it name the wrong anatomy? | Most failures were declines (extra work); a few were silent errors | Both rates reported separately |
| 4 | What exactly does it check: the view only, or also image quality and measurements? | View recognition does not judge tilt, magnification or measurement accuracy | A clear statement of what is and is not checked |
| 5 | Does it remove on-screen text and calipers before analysis? | Cleaning improved results at new hospitals | Yes, described and testable |
| 6 | What does the confidence score mean on a new machine? | Confidence learned in one hospital did not carry over | Results on external machines and a stated rule for when to defer to the physician |
| 7 | Are heat-map explanations validated? | Heat on the anatomy did not predict correct answers | Evidence that maps track correctness, or no claim of reassurance |
| 8 | Were the training scans checked so that no machine supplied most images of one view? | The software could partly predict the view from the machine | Counts of images per machine and view |
| 9 | Can we run a silent pilot on our own scans first? | Only local testing shows local performance, as the ICMR guideline expects | Yes, with access to the raw outputs |
| 10 | Is it licensed as medical-device software, and how are data protected? | Legal obligations in India, including PC-PNDT records | A CDSCO licence, written data-handling terms and no export of identifiable scans |

CDSCO, Central Drugs Standard Control Organization; ICMR, Indian Council of Medical Research; PC-PNDT, Pre-Conception and Pre-Natal Diagnostic Techniques Act.

<!-- PART: table2 -->
## Table 2: A local silent pilot in seven steps

| Step | What to do |
|---|---|
| 1. Decide in advance | Write down what is acceptable before starting, for example a lower 95% confidence bound for correct answers of at least 85 per 100 and an upper bound for wrong-anatomy answers below 2 per 100 |
| 2. Choose scans | Consecutive examinations from each machine the tool will be used on, one saved frame per view per patient; add antenatal scans from the same machine model if pregnant intensive care patients are few; numbers from Table 3 |
| 3. Run the software silently | Record its output without showing it to the physician scanning |
| 4. Reference label and second reading | An experienced sonologist or obstetrician labels each frame's view. A second reader independently reviews every frame where the software and the reference label disagree, every wrong-anatomy answer and a random 10% of agreements. Frames that are not a clean standard view are labelled "not a standard view" using criteria agreed in advance, and are reported separately |
| 5. Score | Mark each frame as correct, declined or wrong anatomy on the free scoring sheet, noting the machine and whether calipers are present |
| 6. Summarise per machine | Calculate results with confidence intervals (free script) and compare them with the thresholds from step 1 |
| 7. Decide and document | Go, go only on some machines, or no-go; repeat after a software update or on a new machine |

The 10% sample of agreements is a pragmatic suggestion by the authors, not an evidence-based figure. The scoring sheet and summary script are freely available (see Data availability statement).

<!-- PART: table3 -->
## Table 3: Scans needed per machine for a silent pilot

| Expected correct answers per 100 scans | Scans for a 95% confidence interval of ±5 points | Scans for a 95% confidence interval of ±3 points |
|---|---|---|
| 80 | {{E14_pilot.precision.80.pm5}} | {{E14_pilot.precision.80.pm3}} |
| 85 | {{E14_pilot.precision.85.pm5}} | {{E14_pilot.precision.85.pm3}} |
| 90 | {{E14_pilot.precision.90.pm5}} | {{E14_pilot.precision.90.pm3}} |
| 95 | {{E14_pilot.precision.95.pm5}} | {{E14_pilot.precision.95.pm3}} |

"Expected correct answers" is the accuracy the pilot team anticipates, for example from the vendor's figures. Each cell is the smallest number of scans for which the 95% Wilson score interval around that proportion is no wider than ±5 or ±3 percentage points. If no wrong-anatomy answer is seen, {{E14_pilot.zero_events_n.below_5}}, {{E14_pilot.zero_events_n.below_2}} and {{E14_pilot.zero_events_n.below_1}} consecutive error-free scans show, with 95% confidence, that such errors occur in fewer than 5, 2 and 1 per 100 scans, respectively. With 100 error-free scans, the upper 95% confidence bound is {{E14_pilot.zero_events_upper.100|dp=1}} per 100.

<!-- PART: supplement -->
# Supplementary Appendix: Technical Details of the Illustrative Audit

This appendix gives the technical details requested by reviewers. It is not needed to follow the main text. All numbers come from the per-image prediction files of the audit; all intervals are 95% confidence intervals from a patient-level cluster bootstrap (2,000 resamples, fixed random seed), so that several images from one patient count as one unit. Comparisons between training recipes use the paired version of the same bootstrap. No test or external set was used for training, tuning, model selection or early stopping.

## S1. Datasets and labels

Training and validation used FETAL_PLANES_DB, split by patient into training, validation and test sets that were fixed before any analysis.[6] The software has eight possible answers: three head views (trans-thalamic, trans-ventricular and trans-cerebellar), abdomen, femur, thorax, maternal cervix, and "not a standard view" (the dataset's "Other" class). The external sets are labelled only by body part: HC18 contains head images only; the United Kingdom subset of the landmark benchmark contains head, abdomen and femur images; the African set contains head, abdomen, femur and thorax images.[16-18] For scoring, the three head views were merged into "head", and every answer was classified as correct (right body part), declined ("not a standard view" for a true standard view) or wrong anatomy (any other body part, including maternal cervix). Each image is assigned to exactly one of the three groups. Patient identifiers came from the file names; in the African set, patient numbers repeat across centres, so they were combined with the country.

## S2. Model designs and training

Six common image-classification designs were used, each starting from weights pre-trained on general photographs (ImageNet): ConvNeXt-Tiny, EfficientNetV2-S, RepVGG-A1, RepVGG-A2, MobileNetV3-Large and EfficientNet-Lite0. All were trained with class-weighted cross-entropy loss, the AdamW optimiser (weight decay 0.01) and a cosine learning-rate schedule, for up to 60 passes over the training data with early stopping after 8 passes without improvement in validation macro-F1 (the average F1 score across the eight answers). Images were resized to 224 × 224 pixels (300 × 300 for EfficientNetV2-S), with random flips, small rotations, shifts and scaling, and brightness, contrast and noise changes. These six "typically built" models were trained once each before this study. ConvNeXt-Tiny is the "typically built model" quoted in the main text.

ConvNeXt-Tiny and EfficientNetV2-S were then retrained three times each (three random seeds) under four pre-registered input-preparation recipes: plain resizing (baseline); scan sector cropped with its shape kept; cleaned input (sector cropped with its shape kept, text outside it removed, detected calipers painted out, and synthetic calipers drawn on training images with probability 0.3); and the combined recipe (cleaned input plus sampling balanced across machines and acquisition settings, with class weights switched off, plus random device-style texture alteration). Two exploratory recipes added only the balanced sampling, or only the texture alteration, to cleaned input. Results for retrained models are averaged over the three seeds.

The software declines when "not a standard view" is its highest-scoring answer. No confidence threshold or abstention rule was set, so nothing about declines was tuned.

## S3. Additional results

**Machine and view.** Features from a general-purpose image model identified the machine model within a single view type with a balanced accuracy of {{E3.models.convnext_tiny.imagenet.within_class_mean|dp=2,ci}}. The association between machine and view in the training and validation data (bias-corrected Cramér's V) was {{E1.cramers_v.trainval.machine_x_class8|dp=2,ci}}. A model trained on images with the anatomy blanked out reached a balanced accuracy of {{E4.modes.nonanat_only.summary.bal_acc_8|dp=2,ci}} over the eight answers, against 0.125 by chance.

**African centres.** For the typically built model, correct answers per 100 scans ranged from {{E13_per100.african_by_centre.Ghana.legacy_convnext_tiny.correct|dp=0,ci}} in Ghana to {{E13_per100.african_by_centre.Algeria.legacy_convnext_tiny.correct|dp=0,ci}} in Algeria, in line with an earlier study of these data.[18]

**Agreement between designs.** Across the six designs, agreement on which external scans were answered wrongly (Fleiss' kappa) was {{E8.by_set.pooled_external.fleiss_kappa|dp=2,ci}}; all six were wrong on {{E8.by_set.pooled_external.all_wrong_share|pct,ci}} of external scans (exploratory).

**Calipers.** Calipers were detected on {{E12.external_with_markers_by_set.ucl|raw}} United Kingdom and {{E12.external_with_markers_by_set.african|raw}} African test images. Drawing calipers onto training-hospital test scans changed the answer in {{E12.add.legacy.changed|dp=1,ci}} of 100 scans and turned a correct answer wrong in {{E12.add.legacy.correct_to_wrong|dp=1,ci}} of 100. Removing detected calipers from external scans changed {{E12.remove.legacy.changed|dp=1,ci}} of 100 answers (exploratory).

**Cleaning (pre-registered secondary comparison).** Retraining on cleaned images changed balanced accuracy on the pooled external scans by {{R5_primary.per_backbone.convnext_tiny.b2_vs_b0|ci}} for ConvNeXt-Tiny and {{R5_primary.per_backbone.tf_efficientnetv2_s.b2_vs_b0|ci}} for EfficientNetV2-S. For FetalCLIP, a separately built fetal ultrasound model whose image features were classified with a simple linear model, cleaning changed balanced accuracy by {{R5_fm_probe.paired_letterbox_minus_resize.pooled|ci}}.[29]

**Equal sampling, texture alteration and the combined recipe.** Compared with cleaning alone, equal sampling per machine changed external balanced accuracy by {{E9.per_backbone.convnext_tiny.components_vs_b2.b2smp-b2|ci}} for ConvNeXt-Tiny and by {{E9.per_backbone.tf_efficientnetv2_s.components_vs_b2.b2smp-b2|ci}} for EfficientNetV2-S, and texture alteration changed it by {{E9.per_backbone.convnext_tiny.components_vs_b2.b2sty-b2|ci}} and {{E9.per_backbone.tf_efficientnetv2_s.components_vs_b2.b2sty-b2|ci}}, respectively (exploratory). Compared with plain resizing, the pre-registered combined recipe changed it by {{R5_primary.per_backbone.convnext_tiny.afp_vs_b0|ci}} and {{R5_primary.per_backbone.tf_efficientnetv2_s.afp_vs_b0|ci}}, respectively.

**Confidence.** "Scans the software could handle alone" is the largest share of scans, taken in order of decreasing confidence, among which at least 95% of answers are correct. For the typically built model on the pooled external scans this was {{E13_per100.models.legacy_convnext_tiny.pooled_external.ai_alone_95|dp=0,ci}} per 100: its single most confident answer was wrong, so no qualifying share existed, while bootstrap resamples that omitted that patient could find a large one. The measure is therefore unstable and its interval wide. The same design retrained three times on plainly resized images reached {{E13_per100.models.b0_convnext_tiny.pooled_external.ai_alone_95|dp=0,ci}} per 100. Because the cut-off is chosen on the same scans, these figures are optimistic upper bounds.

**Heat maps.** Heat maps were computed with Grad-CAM. The pre-registered hypothesis was that the share of heat falling inside expert outlines of the key anatomy would predict correct answers on external scans, for the combined recipe in both designs (hypothesis supported: {{R5_evaluation.p3b_confirmatory.confirmed}}).
