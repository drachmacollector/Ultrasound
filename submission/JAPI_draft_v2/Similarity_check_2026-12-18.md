# Similarity check, 18 December 2026 (pre-check, not the official report)

Files checked: `03_Main_Manuscript_Blinded.docx`, `04–06` tables, `09_Supplementary_Appendix.docx` (text extracted from the Word files).

Compared against (61 texts):
- full texts of 19 cited open-access articles (PubMed Central), 4 arXiv full texts (Geirhos, Adebayo, FetalCLIP, Fiorentino) and 3 local PDFs (Di Vece, DeGrave, Saporta);
- the ICMR 2023 guideline and the CDSCO 2026 software guidance (full text);
- PubMed abstracts of every cited article;
- the copy of the manuscript that is publicly visible on GitHub (`drachmacollector/Ultrasound`, branch `main`, pushed 17 Dec 2026).

Method: a word is "matched" if it lies inside a run of N or more consecutive words that also occurs in a source.

## Against the published literature

| Part | Words | 8-word runs | 6-word runs | 5-word runs |
|---|---|---|---|---|
| Main text (abstract, text, figure legends) | 2,446 | 8 (0.3%) | 34 (1.4%) | 55 (2.2%) |
| Supplementary Appendix | 1,135 | 0 (0.0%) | 6 (0.5%) | 37 (3.3%) |
| Tables 1–3 | 774 | 0 (0.0%) | 19 (2.5%) | 19 (2.5%) |
| Reference list | 1,911 | copied verbatim from PubMed's "Cite" text, so expect ~100% to match online | | |

The only 8-word match is the official name of the Pre-Conception and Pre-Natal Diagnostic Techniques Act. The 5-word matches are all set phrases: organisation names (ICMR, CDSCO), "in low and middle income countries", "severe pre-eclampsia, eclampsia, HELLP syndrome", "12,400 images from 1,792 patients", "CC BY-NC-SA 4.0", "training, validation and test sets".

Expected figure in a service report:
- bibliography excluded (the usual editorial setting): about 1–3%;
- bibliography included, main-manuscript file alone: about 44% ((8 + 1,911) / 4,357 words), all of it reference entries.

## Against the public GitHub copy

All four parts match the public repository 100%, word for word (`docs/research/manuscript/JAPI_submission_v1.md` since 7 Dec, `JAPI_submission_v2.md` since 16–17 Dec, plus cover letter, declarations and SANRA files). A web search on 18 Dec did not find the repository, so it may not be indexed yet. If iThenticate, Turnitin or DrillBit has crawled it, the report will show close to 100% from a single source.
