# JAPI submission package: draft v2

**Manuscript:** Will an Artificial Intelligence Fetal Ultrasound Tool Work on Our Machines? A Narrative Review for Critical Care Physicians with an Illustrative Audit of Public Datasets
**Article type (portal):** Review Articles → Narrative Review
**Authors:** Nakul Bhadade (corresponding), Minal Harde, Rakesh Bhadade
**Status:** second draft, revised after the review by Dr. Rakesh Bhadade (`submission/Nakul Review.docx`) and the corresponding author's instructions of 16 December 2026. Not yet ready to submit (see "Manual steps"). Draft v1 is unchanged in `submission/JAPI_draft_v1/`.

## Files

| File | What it is | Portal tab / file type |
|---|---|---|
| `01_Cover_Letter.docx` | Since 18 December 2026 laid out like the authors' earlier JAPI covering letter (`submission/covering letter.docx`): page 1 the letter to the Editor (guarantor statement; prior publication, support, conflicts, permissions, ethics, supplementary file; copyright transfer; signature), page 2 the contributors' certification and copyright transfer, page 3 the authors with degrees and posts, article type, title, corresponding author's details, page count (Word's count for `03_Main_Manuscript_Blinded.docx`) and word counts. Built by `scripts/manuscript/cover_letter_japi.js`; Calibri 11 pt as in the earlier letter | CL and Forms → Cover letter |
| `02_Title_Page.docx` | Title, running head, authors, affiliations, ORCiDs, corresponding author, word counts | Upload → Title page |
| `03_Main_Manuscript_Blinded.docx` | Title, abstract, keywords, text, references, figure legends; no author information | Upload → Manuscript |
| `04_Table_1.docx`, `05_Table_2.docx`, `06_Table_3.docx` | One table per file | Upload → Table |
| `07_Declarations.docx` | Ethics, consent, data availability, pre-registration, conflicts, funding, CRediT, acknowledgements, AI declaration, ORCiDs | Upload → Declarations |
| `08_SANRA_Checklist.docx` | EQUATOR reporting checklist for narrative reviews | Upload → Reporting checklist |
| `09_Supplementary_Appendix.docx` | **New.** Technical details the reviewer asked for (datasets and labels, the six model designs, training settings, how declines arise, statistics, balanced-accuracy results). Kept out of the main text so that physicians can read it without machine-learning background | Upload → Supplementary file (see note below) |
| `Figures/Figure_1-3.tif` (and `.png`) | Unchanged from v1: 300 dpi, no text on the images, panel letters only | Upload → Figure |
| `REVIEW_COPY_with_figures_and_tables.docx` | Everything in one file for the co-authors, with the supplement at the end. **Not for the portal** | — |
| `not_for_submission/JAPI_draft_v2_GoogleDoc_styled.docx` | Source copy of the Google Doc look, laid out like a published JAPI article (US Letter, three columns, navy title and headings, shaded abstract box, superscript citations linked to their references). **Not for the portal** | — |
| `Similarity_precheck_report.md` | Local text-similarity pre-check (0.2%; only the name of the PC-PNDT Act) | — |
| `counts.json` | Word, reference, table and figure counts | — |

**Google Doc for the co-authors:** "JAPI draft v2" in the corresponding author's Drive (document id `1t9pKknUUEwVdDEoZxBpd-9WJUqRivvGfDfYYnZbRuZQ`). Since 17 December 2026 its styling follows published JAPI articles (`submission/sample paper/JAPI`); the restyle, the new citation format and the PubMed-format references were applied in place through the Google Docs API, so the link is unchanged. It carries no journal name, logo, dates or DOI, because the paper is unpublished. Reference entries use the Heading 6 style (made to look like body text) so that each citation can link to its reference; Google's API cannot create bookmarks. The v1 Google Doc is unchanged.

**Supplementary file.** Neither JAPI instruction document mentions supplementary material, and neither forbids it. If the portal has no slot for it, upload it with the manuscript as an additional file and mention it in the cover letter, or move it to the public repository and change "Supplementary Appendix" in the text to the repository link.

## Word count (how it was counted)

Words are counted as whitespace-separated tokens containing a letter or digit, after removing Markdown symbols (the same rule as v1, implemented in `build_japi_submission.js`). Numbers and confidence intervals count as words.

| Part | v1 | v2 |
|---|---|---|
| Abstract | 192 | **189** (limit 200) |
| Main text, Introduction to Conclusion (includes Methods, take-home messages and Limitations) | 1,991 | **1,776** (limit 2,000) |
| Abstract + main text | 2,183 | **1,965** |
| Figure legends (not counted towards the limit) | 302 | 310 |
| Tables, including footnotes (not counted) | 643 | 762 |
| Supplementary Appendix (not counted) | — | about 1,000 |
| References | 33 | 33 (limit 40) |

The *Instruction to Contributors* says "The article should not exceed 2000 words" without saying what is counted. v2 meets both readings: the main text alone (1,776) and the abstract plus main text (1,965) are under 2,000. Since 17 December citations sit after the full stop as one superscript group per sentence (for example "...was 17.8%.^1,2^"); counted with the method below, a group attached to the last word adds no word, which is why the count fell from 1,806 without any change to the wording. References, tables, legends and the supplement are excluded, as is usual. The 16-page limit (including figures and tables) still cannot be met with the required double spacing.

## Compliance with JAPI rules

Unchanged from v1 (see `submission/JAPI_draft_v1/README.md`), re-checked on 16 December 2026 against *Instruction to Contributors* and *Author Instructions for JAPI* (japi.org): Word files, one component per file; A4, Arial 12 pt, double spacing, 1-inch margins, left aligned, numbered pages; title without abbreviations and stating the design; running head 44 characters; abstract ≤ 200 words, unstructured, no abbreviations; 3–10 MeSH keywords not in the title (now seven: Deep learning; Ultrasonography, prenatal; Point-of-care systems; Intensive care units; Pregnancy complications; Validation study; India); abbreviations defined at first use and not used at the start or end of sentences; Vancouver references numbered in order of first citation (checked by script: 33 listed, all cited, in order), Indian and JAPI references included; **since 17 December, at the corresponding author's request, citations are superscript numbers after the sentence's full stop (ranges with a hyphen, other numbers with commas), each linked to its reference, and every reference indexed in PubMed is written exactly as PubMed's "Cite" (NLM) text, taken from NCBI's citation exporter; the seven sources not in PubMed (ICMR, CDSCO, PC-PNDT Act, NeurIPS paper and three Nature Machine Intelligence papers) are written in the same NLM order from the publisher's own citation metadata.** JAPI's *Instruction to Contributors* asks for reference numbers in brackets; the superscript style matches how JAPI prints its articles, and the editorial office may convert it; tables without internal rules; figure legends on a separate page; declarations as a separate file.

## Manual steps before submission

1. Co-authors: read the Google Doc and comment.
2. Degrees are now taken from the authors' earlier JAPI covering letter (Minal Harde: MBBS, MD, DNB, FIRA; Rakesh Bhadade: MBBS, MD, FICP, FRCP London). Add the corresponding author's postal address with PIN code (`scripts/manuscript/japi_meta.json`); it appears on the title page and page 3 of the cover letter.
   The cover letter states "Nil" for prior publication, support and conflicts of interest, as the earlier letter did: confirm, and make `07_Declarations.docx` say the same. Sign page 1 and update the date (the build prints the day it was run).
3. Complete in `docs/research/manuscript/japi/declarations_v2.md`: conflicts of interest, funding, CRediT roles, acknowledgements, previous presentation, and whether the ethics committee wants an exemption letter. Each author completes the ICMJE form.
4. Check the AI declaration wording (see "Open questions" in the revision notes).
5. Make the repository public and add its link to the Data Availability Statement.
6. Figure 3 licence (CC BY-NC-SA source images): confirm reuse or replace (as in v1).
7. Run the official plagiarism check (iThenticate, Turnitin or DrillBit) on `03_Main_Manuscript_Blinded.docx` and upload the report.
8. All authors sign the JAPI copyright form and confirm co-authorship through the portal email.

## Rebuilding

```
python scripts/research/render_results.py --template docs/research/templates/JAPI_SUBMISSION_v2.template.md --out docs/research/manuscript/JAPI_submission_v2.md
node scripts/manuscript/build_japi_submission.js submission/JAPI_draft_v2 --version v2   # needs Word for the cover letter's page count
node scripts/manuscript/build_gdoc_styled.js        # styled .docx for the Google Doc (upload converts it)
python scripts/manuscript/similarity_check.py --manuscript docs/research/manuscript/JAPI_submission_v2.md --out submission/JAPI_draft_v2/Similarity_precheck_report.md
```
All study numbers are rendered from `results/json`; none are typed by hand. The v1 build is unchanged (`node scripts/manuscript/build_japi_submission.js` without `--version`).
