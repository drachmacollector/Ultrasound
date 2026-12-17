# R8 Walkthrough: clinical translation and the JAPI submission draft

**Dates:** 2026-11-14 to 2026-12-07 · **Branch:** `main` · **Plan:** `docs/research/plans/R8_CLINICAL_TRANSLATION.md` (cf7ffdf)

**Status:** ✅ First submission draft built. Everything in R8 is **post hoc and exploratory**, apart from numbers quoted from the pre-registered R5 analyses.

## 1. Why R8

The study had to end in something a physician can use and a medical journal can publish. JAPI publishes reviews, updates and expert opinion for Indian physicians, with take-home messages, tables of criteria and practical tools. None of its AI articles tells a physician how to check whether a product works on their own machines. R8 turns the audit results into that.

## 2. What was built

| Output | Files |
|---|---|
| O1: results per 100 scans | `scripts/research/e13_per100.py` → `results/{json,tables}/E13_per100.*`, `results/figures/E13_per100_icons.*` |
| O2: calipers on saved frames (E12) | `src/audit/perturb.py::{CaliperAdd, MarkerInpaint}` (tests in `tests/test_perturb.py`), `scripts/research/e12_caliper_stress.py` → `results/{json,tables}/E12.*` |
| O3: silent-pilot tools | `src/eval/samplesize.py` (`tests/test_samplesize.py`), `scripts/research/e14_pilot_tables.py` → `results/{json,tables}/E14_pilot.*`, `scripts/pilot_summary.py` (`tests/test_pilot_summary.py`), `docs/research/pilot/silent_pilot_scoring_sheet.csv` |
| O4: physician checklist | `scripts/research/make_review_figures.py` (`review_fig4_checklist`); Table 1 of the manuscript |
| O5: what the software sees | `scripts/research/make_clinical_figures.py`; JAPI version in `scripts/research/make_japi_figures.py` |
| O6: manuscript | `docs/research/templates/JAPI_SUBMISSION.template.md` → `docs/research/manuscript/JAPI_submission_v1.md` (rendered from JSON; 0 pending) |
| Submission package | `scripts/manuscript/build_japi_submission.js` (docx), `scripts/manuscript/export_pdf.ps1` (PDF via Word), `scripts/manuscript/similarity_check.py` (`tests/test_similarity_check.py`), `docs/research/manuscript/japi/*.md`, `submission/JAPI_draft_v1/` |

The renderer gained a `ci` modifier that prints "point (95% CI lo to hi)", because JAPI reserves square brackets for references (`tests/test_render_results.py`).

## 3. JAPI rules applied

The full compliance table, the conflicts between JAPI's two instruction documents and the manual steps are in `submission/JAPI_draft_v1/README.md`. In short: the manuscript follows the stricter limits of the older *Instruction to Contributors*: an abstract of at most 200 words (192), main text of at most 2,000 words (1,948), at most 40 references (26) and three authors. Layout follows the newer *Author Instructions*: Word files, Arial 12 pt, double spacing, 1-inch margins, page numbers, separate title page, tables, declarations and figures. Figures carry panel letters only; legends are in the text file.

## 4. What changed in the message

- E12 showed that calipers drawn onto clean scans change only about 1 in 100 answers. The earlier draft implied a larger effect, so the manuscript now says the effect of calipers alone is small and that they are not the main reason for failure.
- The 2,000-word limit forced the long draft (`JAPI_review_draft.md`, about 2,900 words) to be cut. Nothing was dropped from Table 1, the pilot protocol or the sample-size table. The cuts were: the separate "Way forward" list (one sentence now ends the Conclusion) and some explanatory text. Box 1 became Table 2, because JAPI lists tables and figures but not boxes.

## 5. Checks

- `python -m pytest`: all tests pass; `check_orphan_json.py` is clean (RESULTS.md has a new R8 section for E12, E13 and E14).
- Word opened every file; the page counts are in the log. The docx files pass the XML schema validation from the docx skill.
- The similarity pre-check found no run of 8 or more words shared with any cited abstract, local full text, the ICMR guideline or the JAPI articles read while drafting, apart from the name "Indian Council of Medical Research".
- An editable Google Doc of the review copy was created in the corresponding author's Drive, with 3 images and 3 tables. One later number change was applied to the same file.

## 6. Open items (humans)

See "Manual steps" in `submission/JAPI_draft_v1/README.md`: affiliations and contacts, declarations, AI disclosure, the repository link, the official plagiarism report, the copyright form, the Figure 3 licence question, and the citation details for references 18 and 26.

## 7. Revision 2 (2026-12-07): India relevance, authors, readable PDF

### India relevance
- The Introduction now opens with the Indian setting:
  - about 25 million births registered a year;
  - the ultrasound equity gap;
  - community health centres with about one-fifth of the specialists they need;
  - MBBS doctors scanning after six months of PC-PNDT training.
- The Introduction also cites the 2026 CDSCO medical-device-software guidance, which asks makers of AI software to show that it works across Indian populations.
- A new section, "Why This Matters for India":
  - explains why both kinds of failure hurt most in district and small private settings;
  - cites an Indian gestational-age model (GARBH-Ini) whose error and image rejection rose at an external New Delhi centre, the same pattern as our audit.
- Table 1 asks for Indian sites and a CDSCO licence. The take-home messages gain "Ask whether the tool was tested on Indian sites and on machines like yours."
- Other text was trimmed to stay under 2,000 words (1,991 now). References were renumbered in order of first citation (33 in total).

### Authors
- Co-author designations and departments come from their February 2026 JAPI article. The ORCiDs match.
- Degrees are marked "to confirm".

### Readable PDF
- `scripts/manuscript/build_readable_pdf.py` renders the same content (title page, abstract, text with figures and tables in place, references, declarations) as HTML and prints it with Edge. Layout: 10.5 pt Cambria, 1.5 line spacing, shaded abstract and take-home boxes, ruled tables, page numbers.
- The submission docx files keep the JAPI layout.

### Google Doc
- The Google Doc was edited in place with minimal paragraph-level edits computed against the new review-copy docx. A re-read shows no remaining differences.

### Next
- `docs/research/plans/R9_INDIA_RELEVANCE.md` proposes a retrospective per-machine audit at TNMC & BYL Nair Hospital as the step that would most strengthen the paper for Indian readers. It is not started and needs IEC approval.

## JAPI draft v2 (16 December 2026)

Draft v2 answers the co-author review and re-aims the paper at physicians who scan at the bedside in medical intensive care units and critical care units. The main text drops statistical and machine-learning terms in favour of results "per 100 scans"; the details reviewers asked for (label harmonisation, the six designs, training settings, how declines arise, the bootstrap, balanced-accuracy results) are in a Supplementary Appendix rendered from the same JSON files. Text: 1,806 words (1,995 with the abstract). Point-by-point changes: `submission/JAPI_draft_v2/REVISION_NOTES_v2.md`. A Google Doc styled like a published MAHAJAPI review was created for the co-authors from `scripts/manuscript/build_gdoc_styled.js`; the submission files keep JAPI's own format.

## Citation format and JAPI look (17 December 2026)

At the corresponding author's request the v2 citations were moved to the end of each sentence and are printed as superscript numbers that link to the reference list, and every reference found in PubMed now reads exactly as PubMed's own "Cite" text. The few sources not in PubMed (two Indian regulatory documents, the PC-PNDT Act, a NeurIPS paper and three Nature Machine Intelligence papers) use the citation details their publishers give. The FetalCLIP preprint has since appeared in NPJ Digital Medicine, so the published article is cited. The co-author Google Doc keeps its link but now looks like a printed JAPI article (three columns, navy headings, shaded abstract box) instead of the MAHAJAPI sample. The wording of the paper did not change; the counted main text fell from 1,806 to 1,776 words only because merged citation groups attached to a word are no longer counted separately.
