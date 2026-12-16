# Revision notes: JAPI draft v1 → v2

Source of comments: `submission/Nakul Review.docx` (Dr. Rakesh Bhadade), plus the corresponding author's instructions of 16 December 2026: write for physicians rather than AI specialists or radiologists, frame the paper for physicians doing bedside ultrasound in critical care units (CCU) and medical intensive care units (MICU), stay within the JAPI word limit, and rewrite the AI declaration on the model of the MAHAJAPI sample paper.

Several review requests asked for more technical detail, while the instructions asked for less technical detail and fewer words. Where the two pulled in different directions, the main text gives one plain sentence and the full detail goes to a new Supplementary Appendix (`09_Supplementary_Appendix.docx`).

## Point-by-point

| Review item | What changed in v2 |
|---|---|
| A1. How view labels were harmonised; how "declined" and "wrong anatomy" were defined | Methods: the external sets label only the body part, so answers were scored at that level; decline and wrong anatomy defined in one sentence each. Supplement S1 gives the eight answers, the per-dataset label sets, the head-view merge and the patient identifiers. |
| A2. Exact six architectures, hyperparameters, loss, abstention thresholds, CI method | Supplement S2: ConvNeXt-Tiny, EfficientNetV2-S, RepVGG-A1, RepVGG-A2, MobileNetV3-Large, EfficientNet-Lite0; class-weighted cross-entropy, AdamW, cosine schedule, early stopping on validation macro-F1; the four pre-registered recipes and two exploratory ones. "Declining" is one of the trained answers, so **no abstention threshold was set or tuned**. CIs: patient-level cluster bootstrap (2,000 resamples), paired for comparisons, not GEE. |
| A3. Weighing fewer declines against more wrong-anatomy answers | New paragraph "Weighing the trade-off": per 100 scans cleaning added 1.9 correct answers, removed 3.6 declines and added 1.7 wrong-anatomy answers; at the bedside, judge a tool first by its wrong-anatomy rate against a ceiling fixed in advance, and accept more declines. |
| A4. Why the CI for "0 (0 to 63) per 100" is so wide | Explained in the text and in the supplement: the model's single most confident external answer was wrong, so no safe cut-off existed; this all-or-nothing measure found a cut-off in bootstrap resamples that left that patient out. |
| B1. View recognition is not diagnostic adequacy or biometric accuracy | New paragraph at the end of "How the Software Reads a Fetal Scan"; new take-home message; Table 1 question 4 replaced with "What exactly does it check: the view only, or also image quality and measurements?" (the old questions 4 and 5 on calipers were merged). |
| B2. Edge cases of cleaning (calipers on boundaries, missed markings) | Added: cleaning can miss markings (Figure 1C) and may blur an anatomical edge where a caliper sat on it. |
| B3. How much second reading in the silent pilot; borderline frames | Table 2 step 4: a second reader reviews every disagreement, every wrong-anatomy answer and a random 10% of agreements; non-standard frames are labelled by criteria agreed in advance and reported separately. The 10% is flagged in the footnote as the authors' pragmatic suggestion. |
| C1. Literature visibly integrated, not only a Methods note | New section "What the Literature Shows" (about 100 words): the 153-study review, the Spain-to-Africa re-tuning study, the Indian gestational-age model's external drop, Indian external validation, reporting standards and heat-map evaluation with clinicians. |
| C2. Citation verification | Every reference was re-mapped after renumbering; a script confirms 33 listed, 33 cited, numbered in order of first citation. The five new references were checked against PubMed. The PC-PNDT and CDSCO citations point to the Act and the CDSCO guidance document. |
| 4. Placeholders | The AI declaration is now written. The other placeholders (degrees, postal address, ethics exemption, repository link, conflicts, funding, CRediT, acknowledgements, previous presentation) need facts only the authors have; they remain in square brackets and are listed in the README. |
| 4. Figure 2 legend vs text | Text gives 0.8 (95% CI 0.4 to 1.2); the legend now says "1 wrong anatomy (0.8 before rounding, as given in the text)". |
| 4. Table 3 footnote | Now states what "expected correct answers" means and that each cell is the smallest number of scans for which the 95% Wilson interval is no wider than ±5 or ±3 percentage points. |
| 4. Hyphenation / punctuation | "De-identified" is used consistently; the line-break hyphen in the v1 PDF came from the PDF layout, not the text. |

## Physician and MICU/CCU focus

- Title now reads "…A Narrative Review for Critical Care Physicians…"; abstract opens with physicians in critical care and medical intensive care units doing bedside ultrasound in pregnant women.
- Introduction rebuilt around intensive care: pregnant and postpartum women in Indian ICUs (an India-led systematic review and an Indian tertiary-unit series), and bedside fetal assessment (heart activity, gestational age, placenta) by intensivists (two critical-care POCUS reviews). AI guidance of novices in echocardiography is cited as a familiar analogue.
- The v1 antenatal-access statistics (births, NFHS ultrasound gap, CHC specialist shortfall, PC-PNDT six-month training rules) and one general-practice AI reference were removed; five references were added. Total stays at 33.
- "Why This Matters for India" became "What This Means for the Intensive Care Unit": portable bedside machines, night-time scanning without a sonologist, pilots that may need antenatal scans from the same machine model because pregnant ICU patients are few.
- Limitations now say the audit images were routine antenatal scans by trained operators on obstetric machines, and that performance on bedside scans by intensivists is unknown and may be lower.
- Jargon removed from the main text: Cramér's V, Fleiss' kappa, "network designs", "input-preparation recipes", "foundation model", Grad-CAM, and balanced-accuracy differences (now per 100 scans, with the balanced-accuracy results in the supplement). Remaining technical terms (deep-learning model, shortcut learning, balanced accuracy, heat map, silent pilot, confidence score) are each explained in plain words where they first appear.
- Radiology framing reduced: the reader is addressed as "the physician" throughout. "Sonologist" now appears only for the specialist: whose skill the software imitates, who is often absent at night, and who (with an obstetrician) provides the reference label in the pilot.

## AI declaration

Modelled on the MAHAJAPI sample ("During the preparation of this manuscript, the author used Claude (Anthropic) and ChatGPT (OpenAI) for …"), with ChatGPT removed and the plural "authors". Two tasks were added to the sample's list because they apply to this paper: "drafting text" and "writing the analysis code".

## Open questions for the authors

1. **AI declaration scope.** The sample lists structuring, tables, language editing, literature search assistance and reference verification. Claude also drafted text and wrote the analysis code, so those were added for an accurate disclosure. Delete them only if the authors are sure they do not apply.
2. **MICU/CCU framing vs the evidence.** The audit data are routine antenatal scans, not ICU scans. The text says so in the Limitations, but the co-authors should confirm that the clinical claims fit Indian MICU practice: that many obstetric ICU patients are managed by physicians, that intensivists use bedside ultrasound for gestational age, and that ICU machines are mostly portable, general-purpose units.
3. **"CCU".** It is expanded as "critical care unit". In many Indian hospitals CCU means coronary care unit; change it if that is what was meant.
4. **Supplementary Appendix.** JAPI's instructions neither mention nor forbid supplementary files; see the README for the fallback.
5. **Title change.** The title now names critical care physicians. The running head is unchanged.
