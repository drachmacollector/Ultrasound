// scripts/manuscript/cover_letter_japi.js
//
// JAPI cover letter (draft v2 onwards), laid out like the covering letter the authors used for an earlier JAPI
// submission (submission/covering letter.docx):
//   page 1  letter to the Editor: subject line, guarantor statement, prior publication / support / conflicts /
//           permissions, copyright transfer, signature block
//   page 2  contributors' certification, copyright transfer in full, rights given to the corresponding author,
//           acknowledgement statement
//   page 3  authors with degrees and posts, article type, title, corresponding author's details, page count,
//           word counts, support and conflicts
// Calibri 11 pt, A4, 1-inch margins, no page numbers (as in that letter). Authors, degrees and contact details come
// from scripts/manuscript/japi_meta.json; the title and word counts from the rendered manuscript; the page count from
// Word's layout of the blinded manuscript. Nothing here is a study result.
"use strict";
const {
  Document, Paragraph, TextRun, ExternalHyperlink, PageBreak, AlignmentType, TabStopType, LevelFormat,
  LineRuleType,
} = require("docx");

const PAGE_W = 11906, PAGE_H = 16838, MARGIN = 1440;
const TEXT_W = PAGE_W - 2 * MARGIN;
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
  "November", "December"];

const t = (text, o = {}) => new TextRun({ text, ...o });
const b = (text, o = {}) => new TextRun({ text, bold: true, ...o });
const P = (children = [], o = {}) => new Paragraph({ children, ...o });
const blank = () => P();
const just = (children, line = 360) =>
  P(children, { alignment: AlignmentType.JUSTIFIED, spacing: { after: 0, line, lineRule: LineRuleType.AUTO } });
const pageBreak = () => P([new PageBreak()]);

/**
 * @param {object} a
 * @param {string} a.title     manuscript title
 * @param {object} a.meta      japi_meta.json
 * @param {object} a.counts    { abstract, body, tables, figures }
 * @param {number|null} a.pages pages of the blinded manuscript as laid out by Word (null: not counted)
 * @param {Date|null} a.date   date printed on the letter (null: a blank line, filled in by hand when signing)
 * @param {string} [a.fit]    optional paragraph on why the article suits the journal
 */
function coverLetter({ title, meta, counts, pages, date, fit }) {
  const corr = meta.authors.find((x) => x.corresponding);
  const corrName = `${corr.honorific ? corr.honorific + " " : ""}${corr.name}`;
  const dateStr = date == null ? "Date: ____________________" : `${String(date.getDate()).padStart(2, "0")}/${MONTHS[date.getMonth()]}/${date.getFullYear()}`;
  const articleType = meta.article_type;                      // "Review Article (Narrative Review)"
  // the title is set on two lines on page 3, split after the question, as the earlier letter splits title and subtitle
  const q = title.indexOf("? ");
  const [titleMain, titleSub] = q > 0 ? [title.slice(0, q + 1), title.slice(q + 2)] : [title, ""];
  const mail = (addr) => new ExternalHyperlink({ link: `mailto:${addr}`,
    children: [new TextRun({ text: addr, style: "Hyperlink" })] });

  // ------------------------------------------------------------------------------------------------ page 1
  const gap = fit ? [] : [blank()];
  const page1 = [
    P([t("To"), t("\t" + dateStr)], { tabStops: [{ type: TabStopType.RIGHT, position: TEXT_W }] }),
    P([t("The Editor")]),
    P([t("Journal of the Association of Physicians of India")]),
    ...(fit ? [blank()] : [blank(), blank(), blank()]),          // the extra paragraph must still fit on one page
    P([b("Sub: Submission of Manuscript for publication")], { alignment: AlignmentType.CENTER }),
    blank(),
    P([b("Dear Sir,")]),
    blank(),
    P([t("We intend to publish an article “"), b(title), t("” in your journal as a "),
       t("narrative review article"), t(". On behalf of all the contributors, I will act as guarantor and will "
       + "correspond with the journal from this point onward.")], { spacing: { after: 80 } }),
    ...(fit ? [P([t(fit)], { spacing: { after: 120 } })] : []),
    P([t("Prior publication: Nil")]),
    ...gap,
    P([t("Support: Nil")]),
    ...gap,
    P([t("Conflicts of interest: Nil")]),
    blank(),
    P([t("Permissions: Nil. The ultrasound images in Figures 1 and 3 come from public research datasets and are "
       + "reproduced under the licences stated in the figure legends.")]),
    blank(),
    P([t("Ethics approval: Not required. The review re-analyses public, de-identified research datasets; no data "
       + "were collected from patients.")]),
    blank(),
    P([t("Supplementary material: A Supplementary Appendix with the technical details is uploaded as a separate "
       + "file.")]),
    blank(),
    P([t("We hereby transfer, assign, or otherwise convey all copyright ownership, including any and all rights "
       + "incidental thereto, exclusively to the journal, in the event that such work is published by the journal.")]),
    blank(),
    P([t("Thanking you,")]),
    blank(),
    P([t("Yours sincerely,")]),
    blank(),
    P([t("Signature:")]),
    blank(),
    P([t(`Corresponding Author: ${corrName}`)], { alignment: AlignmentType.JUSTIFIED }),
    P([t("E-mail: "), mail(meta.corresponding.email)], { alignment: AlignmentType.JUSTIFIED }),
  ];

  // ------------------------------------------------------------------------------------------------ page 2
  const page2 = [
    pageBreak(),
    just([t("Manuscript Title: "), b(title)], 480),
    new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 200, line: 360, lineRule: LineRuleType.AUTO },
      children: [t("I/we certify that I/we have participated sufficiently in the intellectual content, conception and "
      + "design of this work or the analysis and interpretation of the data (when applicable), as well as the writing "
      + "of the manuscript, to take public responsibility for it and have agreed to have my/our name listed as a "
      + "contributor. I/we believe the manuscript represents valid work. Neither this manuscript nor one with "
      + "substantially similar content under my/our authorship has been published or is being considered for "
      + "publication elsewhere, except as described in the covering letter. I/we certify that all the data collected "
      + "during the study is presented in this manuscript and no data from the study has been or will be published "
      + "separately. I/we attest that, if requested by the editors, I/we will provide the data/information or will "
      + "cooperate fully in obtaining and providing the data/information on which the manuscript is based, for "
      + "examination by the editors or their assignees. Financial interests, direct or indirect, that exist or may be "
      + "perceived to exist for individual contributors in connection with the content of this paper have been "
      + "disclosed in this cover letter. Sources of outside support of the project are named in the cover letter.")] }),
    just([]),
    just([t("I/we hereby transfer(s), assign(s), or otherwise convey(s) all copyright ownership, including any and all "
      + "rights incidental thereto, exclusively to the Journal, in the event that such work is published by the "
      + "Journal. The Journal shall own the work, including 1) copyright; 2) the right to grant permission to "
      + "republish the article in whole or in part, with or without fee; 3) the right to produce preprints or reprints "
      + "and translate into languages other than English for sale or free distribution; and 4) the right to "
      + "republish the work in a collection of articles in any other mechanical or electronic format.")]),
    just([]),
    just([t("We give the rights to the corresponding author to make necessary changes as per the request of the "
      + "journal, do the rest of the correspondence on our behalf and act as the guarantor for the manuscript on our "
      + "behalf.")]),
    just([]),
    just([t("All persons who have made substantial contributions to the work reported in the manuscript, but who are "
      + "not contributors, are named in the Acknowledgement and have given me/us their written permission to be "
      + "named. If I/we do not include an Acknowledgement, that means I/we have not received substantial "
      + "contributions from non-contributors and no contributor has been omitted.")]),
  ];

  // ------------------------------------------------------------------------------------------------ page 3
  const authorItem = (a) => {
    const who = `${a.honorific ? a.honorific + " " : ""}${a.name}${a.degree ? ` (${a.degree})` : ""}:`;
    return new Paragraph({ numbering: { reference: "authors", level: 0 }, spacing: { after: 0, line: 240 },
      children: [b(who, { size: 20 }), t(` ${a.affiliation}`, { size: 20 })] });
  };
  const field = (label, value) => just([b(label), t(`: ${value}`)]);
  const page3 = [
    pageBreak(),
    P([b("Authors", { underline: {} })], { spacing: { after: 200 } }),
    ...meta.authors.map(authorItem),
    blank(),
    P([t("Type of article: "), b(articleType)], { alignment: AlignmentType.JUSTIFIED }),
    blank(),
    P([t("Title of the article: "), b(titleMain)], { spacing: { after: titleSub ? 80 : 240 } }),
    ...(titleSub ? [P([t(titleSub)], { spacing: { after: 240 } })] : []),
    P([t("Corresponding Author:")], { alignment: AlignmentType.JUSTIFIED }),
    blank(),
    field("Name", corrName),
    field("Address", meta.corresponding.address),
    field("Phone numbers", meta.corresponding.phone),
    field("E-mail address", meta.corresponding.email),
    P([t(`Total number of pages: ${pages == null ? "[count in Word]" : pages}`)]),
    blank(),
    P([t("Total number of photographs: Nil")]),
    blank(),
    P([t(`Total number of figures and tables: ${counts.figures} figures, ${counts.tables} tables`)]),
    blank(),
    P([t("Word counts:")]),
    blank(),
    P([t(`For abstract: ${counts.abstract}`)]),
    blank(),
    P([t(`For the text: ${counts.body}`)]),
    blank(),
    P([t("Source(s) of support: Nil")]),
    blank(),
    P([t("Conflicting interest (if present, give more details): Nil")]),
  ];

  return new Document({
    creator: "Authors",
    styles: {
      default: { document: { run: { font: "Calibri", size: 22 },
                             paragraph: { spacing: { after: 0, line: 276, lineRule: LineRuleType.AUTO } } } },
    },
    numbering: { config: [{ reference: "authors", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.",
      alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } },
                                              run: { bold: true, size: 20 } } }] }] },
    sections: [{
      properties: { page: { size: { width: PAGE_W, height: PAGE_H },
                            margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
      children: [...page1, ...page2, ...page3],
    }],
  });
}

module.exports = { coverLetter };
