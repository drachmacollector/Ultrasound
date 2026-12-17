// scripts/manuscript/build_gdoc_styled.js
//
// Builds a .docx of the JAPI v2 draft laid out like a published JAPI article, for upload to Google Drive
// (converted to an editable Google Doc for the co-authors). This file is NOT a submission file: the submission
// package (build_japi_submission.js) follows JAPI's own rules (Arial 12, double spacing).
//
// Look taken from published JAPI articles (submission/sample paper/JAPI, 2024-2026): US Letter, white
// "REVIEW ARTICLE" on a navy band, navy Times title, shaded (#D5D6E2) abstract box with keywords, three-column
// body in a Myriad-like sans (Source Sans Pro) at 9 pt, navy small-caps bold headings, superscript citations
// after the full stop that link to their reference, tables with a shaded header row and italic column heads,
// centred serif running head with a rule, navy footer band, 7.5 pt references.
// The live Google Doc was restyled in place through the Docs API on 17 December 2026 (same link); this script
// reproduces that look for a fresh upload.
// Publication metadata (received/accepted dates, DOI, journal footer, "How to cite") is deliberately left out:
// this is an unpublished draft.
//
// Usage (repo root): node scripts/manuscript/build_gdoc_styled.js [out.docx]
"use strict";
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, BorderStyle,
  AlignmentType, Header, Footer, PageNumber, PageBreak, SectionType, ShadingType, LineRuleType, Bookmark, InternalHyperlink,
} = require("docx");

const OUT = path.resolve(process.argv[2] || "submission/JAPI_draft_v2/not_for_submission/JAPI_draft_v2_GoogleDoc_styled.docx");
const MS = "docs/research/manuscript/JAPI_submission_v2.md";
const DECL = "docs/research/manuscript/japi/declarations_v2.md";
const META = JSON.parse(fs.readFileSync("scripts/manuscript/japi_meta.json", "utf8"));
const FIG_DIR = "results/figures/japi";

const SANS = "Source Sans Pro";  // open counterpart of the journal's Myriad Pro
const SERIF = "Times New Roman"; // the journal's title face
const INK = "231F20";
const NAVY = "081F57", BAND = "323D6E", SHADE = "D5D6E2", LINKC = "2B318F";
const BODY = 18;                 // half-points: 9 pt
const PAGE_W = 12240, PAGE_H = 15840, MX = 720, MT = 1000, MB = 920;   // US Letter
const TEXT_W = PAGE_W - 2 * MX;
const COL_GAP = 260;

// ------------------------------------------------------------------------------- text helpers
const minus = (s) => s.replace(/(^|[\s(])-(?=\d)/g, "$1−");

// inline markdown (**bold**, *italic*) plus citations "[1,2]" / "[5-11]" (after the full stop in the source)
// -> superscript numbers in the journal's link colour, each number linked to its reference bookmark
function runs(s, base = {}, { cite = true } = {}) {
  s = minus(s);
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|\[\d+(?:[,-]\d+)*\])/g;
  let last = 0, m;
  const push = (text, extra = {}) => out.push(new TextRun({ text, font: SANS, size: BODY, color: INK, ...base, ...extra }));
  while ((m = re.exec(s))) {
    if (m.index > last) push(s.slice(last, m.index));
    const tok = m[0];
    if (tok.startsWith("**")) push(tok.slice(2, -2), { bold: true });
    else if (tok.startsWith("*")) push(tok.slice(1, -1), { italics: true });
    else if (cite) {
      for (const part of tok.slice(1, -1).split(/([,-])/)) {
        if (!part) continue;
        const r = new TextRun({ text: part, superScript: true, font: SANS, size: BODY, color: LINKC, ...base, bold: false, italics: false });
        out.push(/^\d+$/.test(part) ? new InternalHyperlink({ anchor: `ref_${part}`, children: [r] }) : r);
      }
    } else push(tok);
    last = m.index + tok.length;
  }
  if (last < s.length) push(s.slice(last));
  return out;
}

const SPACING = { line: 270, lineRule: LineRuleType.AUTO, before: 0, after: 0 };

function bodyPara(s, { indent = true, after = 0 } = {}) {
  return new Paragraph({ children: runs(s), alignment: AlignmentType.JUSTIFIED,
    indent: indent ? { firstLine: 220 } : undefined, spacing: { ...SPACING, after } });
}

// small-caps bold section heading, as in the journal
function heading(s, { before = 240 } = {}) {
  return new Paragraph({ keepNext: true, spacing: { before, after: 80 },
    children: [new TextRun({ text: s, font: SANS, size: 23, bold: true, smallCaps: true, color: NAVY })] });
}

function subheading(s) {
  return new Paragraph({ keepNext: true, spacing: { before: 160, after: 60 },
    children: [new TextRun({ text: s, font: SANS, size: 21, bold: true, color: INK })] });
}

// ------------------------------------------------------------------------------- markdown split
function splitParts(md) {
  const parts = {};
  let cur = null;
  for (const line of md.split(/\r?\n/)) {
    const m = line.match(/^<!-- PART: (\w+) -->/);
    if (m) { cur = m[1]; parts[cur] = []; continue; }
    if (line.startsWith("<!--")) continue;
    if (cur) parts[cur].push(line);
  }
  for (const k of Object.keys(parts)) parts[k] = parts[k].join("\n");
  return parts;
}

function blocks(md) {
  const out = [];
  const lines = md.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    if (!l.trim() || l.startsWith("<!--")) continue;
    if (l.startsWith("# ")) out.push({ t: "h1", s: l.slice(2) });
    else if (l.startsWith("## ")) out.push({ t: "h2", s: l.slice(3) });
    else if (l.startsWith("- ")) out.push({ t: "bullet", s: l.slice(2) });
    else if (l.startsWith("|")) {
      const rows = [];
      while (i < lines.length && lines[i].startsWith("|")) {
        const cells = lines[i].trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
        if (!cells.every((c) => /^-+$/.test(c))) rows.push(cells);
        i++;
      }
      i--;
      out.push({ t: "table", rows });
    } else out.push({ t: "p", s: l });
  }
  return out;
}

// ------------------------------------------------------------------------------- tables (journal style)
const NONE = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const RULE = { style: BorderStyle.SINGLE, size: 4, color: "7F7F7F" };

function journalTable(md, widthTotal, fracs) {
  const bl = blocks(md);
  const title = bl.find((b) => b.t === "h2").s;            // "Table 1: Ten questions ..."
  const rows = bl.find((b) => b.t === "table").rows;
  const notes = bl.filter((b) => b.t === "p").map((b) => b.s);
  const [lab, ...rest] = title.split(":");
  const widths = fracs.map((f) => Math.round(f * widthTotal));
  const sz = 17;   // 8.5 pt
  const caption = new Paragraph({ keepNext: true, spacing: { before: 160, after: 60 }, children: [
    new TextRun({ text: `${lab}:`, font: SANS, size: 19, bold: true, color: INK }),
    new TextRun({ text: rest.join(":"), font: SANS, size: 19, color: INK })] });
  const table = new Table({
    width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA }, columnWidths: widths,
    borders: { top: NONE, bottom: NONE, left: NONE, right: NONE, insideHorizontal: NONE, insideVertical: NONE },
    rows: rows.map((r, ri) => new TableRow({ tableHeader: ri === 0, cantSplit: true,
      children: r.map((c, ci) => new TableCell({
        width: { size: widths[ci], type: WidthType.DXA },
        borders: { top: ri === 0 ? RULE : NONE, bottom: ri === 0 || ri === rows.length - 1 ? RULE : NONE, left: NONE, right: NONE },
        margins: { top: 30, bottom: 30, left: 60, right: 60 },
        shading: ri === 0 ? { type: ShadingType.CLEAR, fill: SHADE, color: "auto" } : undefined,
        children: [new Paragraph({ spacing: { line: 240, before: 0, after: 0 },
          children: runs(c, { size: 16, ...(ri === 0 ? { italics: true } : {}) }) })],
      })) })),
  });
  const foot = notes.map((n) => new Paragraph({ spacing: { before: 40, after: 0, line: 240 },
    children: runs(n, { size: 15 }) }));
  return [caption, table, ...foot, new Paragraph({ spacing: { after: 120 }, children: [] })];
}

// ------------------------------------------------------------------------------- figures
function pngSize(file) { const b = fs.readFileSync(file); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20), data: b }; }

function figure(n, legend, maxWpx) {
  const { w, h, data } = pngSize(path.join(FIG_DIR, `Figure_${n}.png`));
  const s = Math.min(maxWpx / w, 520 / h);
  const [lab, ...rest] = legend.replace(/^\*\*Figure \d\.\*\* /, "").split(/(?<=\.) /);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 60 },
      children: [new ImageRun({ type: "png", data, transformation: { width: Math.round(w * s), height: Math.round(h * s) } })] }),
    new Paragraph({ spacing: { before: 0, after: 160, line: 240 }, children: [
      new TextRun({ text: `Fig. ${n}: `, font: SANS, size: 17, bold: true, color: INK }),
      ...runs([lab, ...rest].join(" "), { size: 17 })] }),
  ];
}

// ------------------------------------------------------------------------------- header / footer
const runningHead = new Header({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
  border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "7F7F7F", space: 2 } },
  children: [new TextRun({ text: META.running_head, font: SERIF, size: 20, color: "000000" })] })] });
const emptyHead = new Header({ children: [new Paragraph({ children: [] })] });
const foot = new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
  shading: { type: ShadingType.CLEAR, fill: BAND, color: "auto" },
  children: [
    new TextRun({ children: [PageNumber.CURRENT], font: SANS, size: 17, bold: true, color: "FFFFFF" }),
    new TextRun({ text: "   |   Draft manuscript for co-author review, version 2. Not for citation or circulation.", font: SANS, size: 17, bold: true, color: "FFFFFF" })] })] });

function section(children, { cols = 1, first = false } = {}) {
  return {
    properties: {
      type: first ? undefined : SectionType.CONTINUOUS,
      titlePage: first || undefined,
      page: { size: { width: PAGE_W, height: PAGE_H }, margin: { top: MT, bottom: MB, left: MX, right: MX, header: 560, footer: 520 } },
      column: cols > 1 ? { count: cols, space: COL_GAP, equalWidth: true } : undefined,
    },
    headers: { default: runningHead, first: emptyHead },
    footers: { default: foot, first: foot },
    children,
  };
}

// ------------------------------------------------------------------------------- content
function main() {
  const md = fs.readFileSync(MS, "utf8");
  const parts = splitParts(md);
  const mainMd = parts.main;
  const title = mainMd.match(/^# (.+)$/m)[1];
  const abstract = mainMd.split("## Abstract")[1].split("**Keywords:**")[0].trim();
  const keywords = mainMd.match(/\*\*Keywords:\*\* (.+)/)[1];
  const body = md.split("<!-- BODY START -->")[1].split("<!-- BODY END -->")[0];
  const refs = mainMd.split("## References")[1].split("## Figure Legends")[0].trim().split(/\r?\n/).filter((l) => /^\d+\. /.test(l));
  const legends = {};
  for (const m of mainMd.matchAll(/^\*\*Figure (\d)\.\*\* (.+)$/gm)) legends[m[1]] = m[0];
  const decl = fs.readFileSync(DECL, "utf8");
  const declSec = (name) => decl.split(`## ${name}`)[1].split("\n## ")[0].trim();

  const A = META.authors;
  const sup = (t) => new TextRun({ text: t, superScript: true, font: SANS, size: 20, color: INK });

  // ---- first page, full width: label, title, authors, status line, abstract box
  const top = [
    new Paragraph({ spacing: { before: 0, after: 200 }, shading: { type: ShadingType.CLEAR, fill: BAND, color: "auto" },
      children: [new TextRun({ text: "REVIEW ARTICLE", font: SANS, size: 21, bold: true, color: "FFFFFF" })] }),
    new Paragraph({ spacing: { before: 0, after: 160, line: 240 },
      children: [new TextRun({ text: title, font: SERIF, size: 38, color: NAVY })] }),
    new Paragraph({ spacing: { before: 0, after: 60 }, children: A.flatMap((a, i) => [
      ...(i ? [new TextRun({ text: ", ", font: SANS, size: 20, color: INK })] : []),
      new TextRun({ text: a.name, font: SANS, size: 20, color: INK }), sup(String(i + 1)), ...(a.corresponding ? [sup("*")] : [])]) }),
    new Paragraph({ spacing: { before: 0, after: 200 }, children: [
      new TextRun({ text: "Draft version 2 for co-author review, 17 December 2026. Not submitted, not peer reviewed.", font: SANS, size: 17, italics: true, color: "000000" })] }),
    new Table({
      width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: [TEXT_W],
      borders: { top: NONE, bottom: NONE, left: NONE, right: NONE, insideHorizontal: NONE, insideVertical: NONE },
      rows: [new TableRow({ children: [new TableCell({
        width: { size: TEXT_W, type: WidthType.DXA },
        shading: { type: ShadingType.CLEAR, fill: SHADE, color: "auto" },
        borders: { top: NONE, bottom: NONE, left: NONE, right: NONE },
        margins: { top: 180, bottom: 180, left: 200, right: 200 },
        children: [
          new Paragraph({ spacing: { after: 60 }, children: [new TextRun({ text: "Abstract", font: SANS, size: 23, bold: true, smallCaps: true, color: NAVY })] }),
          new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { ...SPACING, after: 80 }, children: runs(abstract, { size: 17 }) }),
          new Paragraph({ alignment: AlignmentType.LEFT, spacing: { ...SPACING }, children: [
            new TextRun({ text: "Keywords: ", font: SANS, size: 17, bold: true, color: INK }),
            new TextRun({ text: keywords.replace(/;/g, ",") + ".", font: SANS, size: 17, color: INK })] }),
        ] })] })],
    }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];

  // ---- affiliation box (sits in the column after the Introduction, as in the journal's first page)
  const ruleTop = {};
  const ruleBot = {};
  const BOX = { type: ShadingType.CLEAR, fill: SHADE, color: "auto" };
  const corr = A.find((a) => a.corresponding);
  const infoP = (label, text, border = {}) => new Paragraph({ spacing: { before: 0, after: 0, line: 240 }, border, shading: BOX,
    children: [...(label ? [new TextRun({ text: label, font: SANS, size: 15, bold: true, color: INK })] : []),
      new TextRun({ text, font: SANS, size: 15, color: INK })] });
  const info = [
    new Paragraph({ spacing: { before: 200, after: 0 }, shading: BOX, children: A.flatMap((a, i) => [
      new TextRun({ text: String(i + 1), superScript: true, font: SANS, size: 15 }),
      new TextRun({ text: `${a.affiliation}${i < A.length - 1 ? "; " : ""}`, font: SANS, size: 15, color: INK })]) }),
    infoP("Corresponding Author: ", `${corr.name}, ${corr.affiliation}, Phone: ${META.corresponding.phone}, e-mail: ${META.corresponding.email}`),
    infoP("Source of support: ", declSec("Source of Support (Funding)")),
    infoP("Conflict of interest: ", declSec("Conflict of Interest"), ruleBot),
    new Paragraph({ spacing: { after: 160 }, children: [] }),
  ];

  // ---- body, two columns, with full-width breaks for figures and Table 1
  const sections = [section(top, { first: true })];
  let col = [];
  const flushCols = () => { if (col.length) sections.push(section(col, { cols: 3 })); col = []; };
  const wide = (children) => { flushCols(); sections.push(section(children)); };
  const afterSection = {   // full-width blocks placed at the end of the section that first cites them
    "How the Software Reads a Fetal Scan": () => figure(1, legends["1"], 600),
    "What Happened at New Hospitals in Our Audit": () => figure(2, legends["2"], 470),
    "Can Heat-map Explanations be Trusted?": () => figure(3, legends["3"], 600),
    "What This Means for the Intensive Care Unit": () => [
      ...journalTable(parts.table1, TEXT_W, [0.05, 0.33, 0.33, 0.29]),
      ...journalTable(parts.table2, TEXT_W, [0.24, 0.76]),
      ...journalTable(parts.table3, TEXT_W, [0.34, 0.33, 0.33])],
  };
  let curSec = null, firstInSec = true;
  const closeSec = () => {
    if (curSec === "Introduction") col.push(...info);
    if (afterSection[curSec]) wide(afterSection[curSec]());
  };
  for (const b of blocks(body)) {
    if (b.t === "h2") {
      closeSec();
      curSec = b.s; firstInSec = true;
      col.push(heading(b.s.replace("Take-home Messages for Physicians", "Take-home Messages for Physicians"), { before: col.length ? 240 : 0 }));
    } else if (b.t === "bullet") {
      col.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, bullet: { level: 0 }, spacing: { ...SPACING, after: 40 }, children: runs(b.s) }));
    } else {
      col.push(bodyPara(b.s, { indent: !firstInSec && !b.s.startsWith("**") }));
      firstInSec = false;
    }
  }
  closeSec();

  // ---- end matter and references, still in two columns
  const endSec = (h, text) => { col.push(heading(h)); col.push(bodyPara(text, { indent: false })); };
  endSec("Data Availability", declSec("Data Availability Statement"));
  endSec("Acknowledgment", declSec("Acknowledgements"));
  endSec("Authors' Contribution", declSec("Author Contributions (CRediT)"));
  endSec("AI Declaration", declSec("Artificial Intelligence Declaration"));
  col.push(heading("References"));
  for (const r of refs) {
    const [, n, text] = r.match(/^(\d+)\. (.+)$/);
    col.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { before: 0, after: 10, line: 226 }, indent: { left: 280, hanging: 280 },
      children: [new Bookmark({ id: `ref_${n}`, children: [new TextRun({ text: `${n}. `, font: SANS, size: 15, color: INK })] }),
                 ...runs(text, { size: 15 }, { cite: false })] }));
  }
  flushCols();

  // ---- supplementary appendix on a new page, one column
  const sup2 = [new Paragraph({ children: [new PageBreak()] })];
  for (const b of blocks(parts.supplement)) {
    if (b.t === "h1") sup2.push(heading(b.s, { before: 0 }));
    else if (b.t === "h2") sup2.push(subheading(b.s));
    else sup2.push(bodyPara(b.s, { indent: false, after: 80 }));
  }
  sections.push(section(sup2));

  const doc = new Document({
    creator: "Authors", title,
    styles: { default: { document: { run: { font: SANS, size: BODY, color: INK } } } },
    sections,
  });
  return Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", path.relative(process.cwd(), OUT), sections.length, "sections"); });
}

main();
