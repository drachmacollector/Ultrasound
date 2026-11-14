# R8: Clinical translation for a JAPI review (written 2026-11-14)

**Why this phase exists.** The study's findings are sound, but they are stated in ML terms: balanced accuracy, ablations, decodability. The target journal is JAPI, which general physicians read. R8 turns the evidence into outputs a physician, sonologist or hospital committee can use and understand. It runs no new clinical study and makes no clinical claims. Its outputs are decision tools, practice points and a manuscript.

R8 supersedes the review budget in proposal §9.1 (about 2,000 words, 4 figures); see "Format" below. Everything new in R8 is labelled post hoc, as in R7. The CLAUDE.md hard rules apply unchanged.

## What JAPI publishes (checked 2026-11-14)

Sources:
- JAPI *Author Instructions* PDF (japi.org);
- issues 73/1–73/3 (January–March 2025);
- four full texts:
  - "Role of Desmopressin in Bleeding Disorders: What Indian Physicians Need to Know?" (Update Article);
  - "Management of Vasodilatory Shock: A Concise Review";
  - "Hypertension-mediated Organ Damage Care in India Go-Real (Guidelines tO Real World) Application: Expert Opinion";
  - "Navigating the AI Revolution: The Future of General Practice in India" (Point of View);
- the 2025 JAPI scoping review "Leveraging AI Tools to Bridge the Healthcare Gap in Rural Areas in India".

**Article types.** The site sections are:
- Review Article (narrative or systematic, including meta-analysis);
- Update Article ("What Indian physicians need to know");
- Expert Consensus / Expert Opinion;
- Point of View;
- Pictorial CME;
- Original Article.

**Format rules.**
- The author instructions give **no word, reference or figure limits for reviews**. Editorials are ≤ 1,500 words / 10 references; letters ≤ 1,000 words / 4 references.
- Authors must upload the **EQUATOR reporting checklist** for their study type.
- Also required:
  - a Declarations document (ethics, consent, data availability, funding, COI, CRediT contributions);
  - a plagiarism report;
  - ORCiD for every author;
  - a cover letter to the Editor-in-Chief;
  - a running head ≤ 45 characters.
- There are no article processing charges, and articles are published under CC BY-NC 4.0.
- Negative results "with sufficient power" are explicitly welcome.

**What JAPI reviews deliver.** They are practical and India-specific:
- They open with the **Indian burden** in numbers.
- They give **tables of tools and criteria** and **"at a glance" management figures and algorithms**.
- They recommend simple **bedside tools** (e.g. the Amsler grid, MMSE).
- They end with **"Take-home messages for clinicians"** and a **"Way forward"**.
- Expert-opinion pieces explicitly bridge "guidelines to the real world".

**What JAPI's AI pieces lack.** The 2025 AI items are high-level, about promise, barriers and ethics. None gives physicians a **concrete way to check whether an AI imaging tool works on their own machines**. That gap is what R8 fills.

## Outputs (who uses each, and what evidence it rests on)

| # | Output | User | Evidence | Compute |
|---|---|---|---|---|
| O1 | **"Out of 100 scans" summary.** For each external site and in distribution: correct; "AI declines" (says not a standard view → extra work); "AI names the wrong anatomy" (silent error → safety). Plus how many scans a clinician must still review if the AI is trusted only when confident (coverage at 95% accuracy). Icon-array figure. | physicians, procurement committees | existing per-image predictions (legacy convnext, R5 B0, R5 B2) | CPU |
| O2 | **Caliper stress test (E12).** Same scans with and without measurement markers. (a) Synthetic calipers drawn on clean in-distribution test scans; (b) detected calipers removed from external scans. Report "the AI's answer changed in N of 100 scans" and how cleaning-trained (B2) models compare. | sonologists, sonographers | new predictions on perturbed copies of existing images | GPU ~1 h |
| O3 | **Local "silent pilot" protocol** for an Indian hospital. Steps; a scoring sheet (AI output vs sonologist label: correct / declined / wrong anatomy, per machine); a **sample-size table** (scans needed per plane and machine for a target confidence-interval width); go/no-go rules the institution sets in advance. Mapped to ICMR 2023 principles (paraphrased; §1.6 testing at each new site, §2.2 independently collected validation data, §2.3 local validation). | hospital AI/ethics committees, heads of departments | statistics only (Wilson intervals) | CPU |
| O4 | **Pre-adoption checklist, physician version** (10 questions). For each: why it matters (evidence from this study, in plain numbers), what a good answer looks like, and the ICMR principle. Replaces review figure 4. | physicians, procurement | R1–R7 results | none |
| O5 | **"What the AI sees" pictorial figure.** Public CC BY images (African set; HC18) showing calipers, on-screen text and sector shape, and the same frame after cleaning. No FPDB filenames, no patient identifiers. | all readers | E11 tool | CPU |
| O6 | **Manuscript** (JAPI Review Article, narrative review with a structured search and an illustrative public-data audit). Rendered from a template, so every number comes from JSON. It includes Take-home messages for clinicians, Way forward, Declarations, and the SANRA checklist for narrative reviews. | journal | all of the above | none |

## Manuscript outline (target 3,500–4,500 words; ≤ 40 references; 5–6 figures and tables)

1. **Abstract** (unstructured, about 250 words).
2. **Introduction.** Antenatal ultrasound in India: the coverage and quality gap. AI tools are arriving, and physicians and hospitals will be asked to adopt them.
3. **How an AI tool reads a fetal scan**, in plain language (Figure: schematic).
4. **Why tools fail on a new machine.** The literature, then our audit as a worked example:
   - O1: out of 100 scans;
   - failures are shared across very different AI designs (E8);
   - most failures are "declines", not wrong anatomy.
5. **What on the screen misleads the AI.** O2 and O5: calipers, on-screen text, sector shape.
6. **Can heatmaps ("explanations") be trusted?** Our pre-registered test failed: on-anatomy heatmaps did not predict a correct answer.
7. **What helps and what does not.** Cleaning the image helps, including for a foundation model; device-balanced training hurt. Practical meaning: ask vendors how the input is prepared.
8. **What this means for Indian hospitals.**
   - O4 checklist (Table);
   - O3 silent-pilot protocol (Box and sample-size table);
   - ICMR 2023 alignment;
   - PC-PNDT note (plane classifiers do not determine sex, but data handling still falls under the Act).
9. **Take-home messages for clinicians** (5–7 bullets).
10. **Way forward:**
    - prospective Indian multi-device validation (ethics approval needed; O3 is its protocol);
    - clinician-annotated landmarks;
    - vendor reporting standards.
11. **Declarations:**
    - ethics: public de-identified data only;
    - data and code availability;
    - CRediT;
    - COI;
    - funding.

## Boundaries

- No statement that any tool improves patient outcomes or is safe for clinical use.
- The study used public research datasets, not Indian hospital data. This is said plainly, and the local pilot is presented as what a hospital must do *before* trusting any tool.
- Post-hoc findings (R7, E12, O1) are labelled exploratory in the manuscript.
- A **clinician co-author** (obstetrics or radiology) is strongly recommended to review sections 2, 5 and 8 (human item).

## Order

1. O1 (CPU, existing predictions), then O2 (GPU, small).
2. O3 (sample-size calculator with hand-computed tests, scoring-sheet template).
3. O4 and O5 figures.
4. O6 manuscript template, rendered with `render_results.py`; word count and checks.
5. Walkthrough, log, commit.
