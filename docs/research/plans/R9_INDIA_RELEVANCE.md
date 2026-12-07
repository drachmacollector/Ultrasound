# R9 — Making the study count for Indian practice (proposal, not started)

Status: **proposal for the authors' decision** (written 2026-12-07). Nothing here has been run.
Hard rules from `CLAUDE.md` apply to every option: models stay frozen, and new Indian data are an
external test set only (never used for training, tuning or threshold choice).

## 1. Where the manuscript stands

The JAPI draft is a narrative review with an illustrative audit of public European and African data.
It now explains why the problem matters in India, with cited evidence:
- the birth volume;
- the specialist gap in community health centres;
- MBBS doctors scanning after six months of PC-PNDT training;
- the ICMR 2023 guideline and the 2026 CDSCO medical-device-software guidance;
- an Indian gestational-age model whose error and rejection rate rose at an external New Delhi site.

**What it cannot yet say is how these tools behave on Indian machines.** Its own Limitations
paragraph admits this. For an Indian journal this is the most likely reviewer objection, and it is
the one gap that only new Indian data can close.

## 2. Options, ranked by value to JAPI readers

| # | Option | What it adds | Needs | Effort | Value |
|---|---|---|---|---|---|
| A | **Retrospective per-machine audit at TNMC & BYL Nair Hospital** | First Indian per-machine results: correct, declined and wrong anatomy per 100 scans, with CIs | IEC approval (waiver of consent for de-identified retrospective images); co-author as principal investigator; one reader | 6–10 weeks, mostly waiting for the IEC | **Highest**: turns the main limitation into the main finding |
| B | Prospective silent pilot (the protocol in Table 2) on 2–3 Nair machines | Shows the recommended protocol working in an Indian hospital; per-machine go/no-go | IEC approval; sonologist time; 1–3 months of scanning | 3–6 months | High; best as a second paper |
| C | Indian guidance column in Table 1 | Maps each vendor question to the ICMR 2023 principle and the CDSCO 2026 guidance section it serves | Reading both documents; no data | 1 day | Moderate; tables do not count towards the 2,000 words |
| D | Simulated "older or portable machine" stress test | Effect of lower resolution, compression, speckle, narrower sectors and gain changes on the frozen models | No ethics; about a day of GPU | 2–3 days | Low to moderate; simulated, so reviewers may discount it |
| E | Machine and practice survey of sonologists and physicians (machines, frame-saving habits, calipers, awareness of AI tools) | Describes the Indian machine mix the review talks about | IEC (minimal risk); a short online form | 2–3 months | Moderate; separate short report |
| F | Local-adaptation learning curve ("how many local scans does a vendor need?") | Practical number for procurement | Leave-one-machine-out inside FPDB train+val only, because the African, UCL and HC18 sets are test-only under the hard rules | 3–5 days | Moderate; proxy only |
| G | Collaboration for Indian cohort images (for example GARBH-Ini, THSTI) | Larger, multi-site Indian test set | Data-access agreement | 6+ months | High but slow |

## 3. Recommended plan

**Step 1. Now, before the physicians' review.** Do option C, and optionally D, labelled exploratory.
Neither needs ethics approval, and neither changes the word count much.

**Step 2. Start option A immediately.** This is the critical path.

1. **Principal investigator.** Minal Harde or Rakesh Bhadade, since a student cannot be PI. The IEC application is to the TNMC ethics committee.
2. **Design.** Retrospective and cross-sectional. Consecutive stored second- and third-trimester standard-plane frames from 3–4 machines in routine use, for example a radiology department system, an obstetric department system and a portable unit.
3. **Frames.** One frame per view per patient. Exclude genital-region frames and any frame showing fetal sex. Keep it simple and in line with PC-PNDT.
4. **Sample size.** From Table 3: about 141 frames per machine for a 95% CI of ±5 at 90% correct, so about 500–600 frames in total. One obstetric sonologist labels each frame's view (about 10–15 hours of work). A second reader re-labels a 10% sample for agreement.
5. **Data handling.**
   - Frames are exported and de-identified (patient details cropped or masked, file names replaced by `nair_<n>`) on a hospital computer.
   - Inference runs offline on that computer with the frozen models and the cleaning tool.
   - No identifiable image leaves the hospital; only the scored per-frame table leaves.
6. **Analysis.**
   - The existing pipeline is used unchanged (`e13_per100.py`-style per-100 summaries, `scripts/pilot_summary.py`, patient-cluster bootstrap).
   - Per machine, and pooled.
   - Cleaned versus uncleaned models (the B2 − B0 contrast) as the one pre-specified comparison.
   - A short OSF amendment is registered before any frame is scored.
7. **What changes in the paper.** The Results gain an "Indian machines" paragraph and one figure (per-machine icon arrays). The Limitations paragraph shrinks. The article could then be re-typed as an original article. JAPI caps every article at 2,000 words, so the word budget does not change and review material would be trimmed.

**Step 3. Choose the publication route** once the IEC timeline is known.
- *If approval is likely within about 8 weeks:* hold the review, add the Nair audit, and submit one stronger paper.
- *If not:* submit the review now, and prepare the Nair audit, then the prospective pilot (option B), as an original article.

The review already ends by calling for exactly this study, which makes the follow-up a natural sequel.

## 4. What option A would and would not show

- **Would show:** whether accuracy on Indian machines resembles the 82-per-100 external figure or the 94-per-100 home figure; whether failures are mostly declines (extra work) or wrong anatomy (silent error); whether cleaning helps on Indian frames; and whether one machine type, such as portable units, is clearly worse.
- **Would not show:** patient outcomes, the performance of any commercial product, or results beyond one tertiary hospital. A district-hospital site (through option B or a partner hospital) would be the next step.

## 5. Documents to prepare for the IEC (can be drafted on request)

- Protocol (2–3 pages) and a waiver-of-consent justification.
- Data-handling SOP covering de-identification, PC-PNDT compliance and offline analysis.
- Scoring sheet (already exists: `scripts/pilot_summary.py` input format).
- Investigator CVs and good clinical practice (GCP) certificates.
- OSF amendment text.
