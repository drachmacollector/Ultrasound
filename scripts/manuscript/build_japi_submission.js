// scripts/manuscript/build_japi_submission.js
//
// Builds the JAPI submission files from the rendered manuscript (no numbers are typed here):
//   docs/research/manuscript/JAPI_submission_v1.md   (rendered from JSON by render_results.py)
//   docs/research/manuscript/japi/{cover_letter,declarations,sanra_checklist}.md   (v2: cover letter from cover_letter_japi.js)
//   scripts/manuscript/japi_meta.json                  (authors, running head)
//   results/figures/japi/Figure_{1,2,3}.{png,tif}      (make_japi_figures.py)
//
// JAPI format (Author Instructions for JAPI; Instruction to Contributors): Microsoft Word, A4, Arial 12 pt,
// double spacing, 1-inch margins, left aligned, all pages numbered; title page, main text, each table,
// declarations and figures as separate files; references as numbers in brackets; tables without internal rules.
//
// Usage (repo root):  node scripts/manuscript/build_japi_submission.js [outDir] [--version v2]
//   v1 (default): JAPI_submission_v1.md + japi/{cover_letter,declarations,sanra_checklist}.md
//   v2:           JAPI_submission_v2.md + japi/*_v2.md, plus 09_Supplementary_Appendix.docx
"use strict";
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, BorderStyle,
  AlignmentType, Footer, PageNumber, PageBreak, LineRuleType, Bookmark, InternalHyperlink,
} = require("docx");

const { execFileSync } = require("child_process");
const { coverLetter } = require("./cover_letter_japi");

const ROOT = process.cwd();
const ARGS = process.argv.slice(2);
const vi = ARGS.indexOf("--version");
const VERSION = vi >= 0 ? ARGS[vi + 1] : "v1";
const POS = ARGS.filter((a, i) => !a.startsWith("--") && (vi < 0 || i !== vi + 1));
const OUT = path.resolve(POS[0] || `submission/JAPI_draft_${VERSION}`);
const MS = `docs/research/manuscript/JAPI_submission_${VERSION}.md`;
const SFX = VERSION === "v1" ? "" : `_${VERSION}`;
const JAPI = (name) => `docs/research/manuscript/japi/${name}${SFX}.md`;
const META = JSON.parse(fs.readFileSync("scripts/manuscript/japi_meta.json", "utf8"));
const FIG_DIR = "results/figures/japi";
const FONT = "Arial";
const SIZE = 24;             // half-points: 12 pt
const DOUBLE = 480;          // line spacing: double
const PAGE_W = 11906, PAGE_H = 16838, MARGIN = 1440;   // A4, 1 inch
const TEXT_W = PAGE_W - 2 * MARGIN;                       // 9026 DXA

// ------------------------------------------------------------------------------------------ markdown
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
    if (!l.trim() || l.trim() === "---" || l.startsWith("<!--")) continue;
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

const minus = (s) => s.replace(/(^|[\s(])-(?=\d)/g, "$1−");

// Citations sit after the sentence's full stop in the markdown as "[1,2]" or "[5-11]" and are set as
// superscript numbers without brackets. Where the document carries the reference list (LINK = true), each
// number links to its reference (Word bookmark "ref_<n>"), so clicking it jumps to the reference.
let LINK = false;
function citeRuns(list, base) {
  const out = [];
  for (const tok of list.split(/([,-])/)) {
    if (!tok) continue;
    const r = new TextRun({ text: tok, superScript: true, ...base });
    out.push(LINK && /^\d+$/.test(tok) ? new InternalHyperlink({ anchor: `ref_${tok}`, children: [r] }) : r);
  }
  return out;
}

function runs(s, base = {}) {
  s = minus(s);
  const out = [];
  // v1 keeps its bracketed citations as plain text, so its files rebuild unchanged
  const re = VERSION === "v1" ? /(\*\*[^*]+\*\*|\*[^*]+\*)/g : /(\*\*[^*]+\*\*|\*[^*]+\*|\[\d+(?:[,-]\d+)*\])/g;
  let last = 0, m;
  while ((m = re.exec(s))) {
    if (m.index > last) out.push(new TextRun({ text: s.slice(last, m.index), ...base }));
    const tok = m[0];
    if (tok.startsWith("**")) out.push(new TextRun({ text: tok.slice(2, -2), bold: true, ...base }));
    else if (tok.startsWith("*")) out.push(new TextRun({ text: tok.slice(1, -1), italics: true, ...base }));
    else out.push(...citeRuns(tok.slice(1, -1), base));
    last = m.index + tok.length;
  }
  if (last < s.length) out.push(new TextRun({ text: s.slice(last), ...base }));
  return out;
}

const para = (s, opt = {}) => new Paragraph({ children: runs(s, opt.run || {}), ...opt.p });
const heading = (s, size = SIZE) =>
  new Paragraph({ children: [new TextRun({ text: s, bold: true, size })], keepNext: true,
                  spacing: { before: 240, after: 0 } });

// tables: no internal rules; a rule above and below the header row and at the end (Instruction to Contributors)
function table(rows, widths) {
  const n = rows[0].length;
  widths = widths || Array(n).fill(Math.floor(TEXT_W / n));
  const total = widths.reduce((a, b) => a + b, 0);
  const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const rule = { style: BorderStyle.SINGLE, size: 6, color: "000000" };
  return new Table({
    width: { size: total, type: WidthType.DXA },
    columnWidths: widths,
    borders: { top: none, bottom: none, left: none, right: none, insideHorizontal: none, insideVertical: none },
    rows: rows.map((r, ri) => new TableRow({
      tableHeader: ri === 0,
      children: r.map((c, ci) => new TableCell({
        width: { size: widths[ci], type: WidthType.DXA },
        borders: {
          top: ri === 0 ? rule : none,
          bottom: ri === 0 || ri === rows.length - 1 ? rule : none,
          left: none, right: none,
        },
        margins: { top: 40, bottom: 40, left: 80, right: 80 },
        children: [new Paragraph({ children: runs(c, ri === 0 ? { bold: true } : {}) })],
      })),
    })),
  });
}

const TABLE_WIDTHS = {
  table1: [700, 2900, 2900, 2526],
  table2: [2500, 6526],
  table3: [3026, 3000, 3000],
};

function mdToChildren(md, opts = {}) {
  const ch = [];
  let inRefs = false;
  for (const b of blocks(md)) {
    if (b.t === "h2" || b.t === "h1") inRefs = b.s === "References";
    const rm = VERSION !== "v1" && inRefs && b.t === "p" && b.s.match(/^(\d+)\. (.+)$/);
    if (rm) {   // reference entry: number carries the bookmark that in-text citations link to
      ch.push(new Paragraph({ children: [new Bookmark({ id: `ref_${rm[1]}`, children: [new TextRun({ text: `${rm[1]}. ` })] }),
                                         ...runs(rm[2])] }));
      continue;
    }
    if (b.t === "h1") ch.push(new Paragraph({ children: [new TextRun({ text: b.s, bold: true, size: 28 })],
                                              spacing: { after: 240 } }));
    else if (b.t === "h2") ch.push(heading(b.s));
    else if (b.t === "bullet") ch.push(new Paragraph({ children: runs(b.s), numbering: { reference: "bullets", level: 0 } }));
    else if (b.t === "table") ch.push(table(b.rows, opts.widths));
    else ch.push(para(b.s));
    if (opts.after) opts.after(b, ch);
  }
  return ch;
}

// ------------------------------------------------------------------------------------------ document
function doc(children, { footer = true } = {}) {
  return new Document({
    creator: "Authors",
    styles: {
      default: { document: { run: { font: FONT, size: SIZE },
                             paragraph: { spacing: { line: DOUBLE, lineRule: LineRuleType.AUTO, after: 120 },
                                          alignment: AlignmentType.LEFT } } },
    },
    numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: "bullet", text: "•",
      alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] }] },
    sections: [{
      properties: { page: { size: { width: PAGE_W, height: PAGE_H },
                            margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
      footers: footer ? { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: [PageNumber.CURRENT] })] })] }) } : undefined,
      children,
    }],
  });
}

// pages of a .docx as Word lays it out (null when Word is not available)
function wordPages(file) {
  try {
    const out = execFileSync("powershell", ["-NoProfile", "-File", "scripts/manuscript/count_pages.ps1", file],
                             { encoding: "utf8", timeout: 180000 });
    const n = parseInt(out.trim().split(/\r?\n/).pop(), 10);
    return Number.isFinite(n) ? n : null;
  } catch (e) { console.warn("page count failed:", e.message); return null; }
}

async function write(d, name) {
  const buf = await Packer.toBuffer(d);
  fs.writeFileSync(path.join(OUT, name), buf);
  console.log("wrote", path.relative(ROOT, path.join(OUT, name)));
}

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20), data: b };
}

function figureImage(n, maxWpx = 590, maxHpx = 760) {
  const { w, h, data } = pngSize(path.join(FIG_DIR, `Figure_${n}.png`));
  const s = Math.min(maxWpx / w, maxHpx / h);
  return new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true,
    children: [new ImageRun({ type: "png", data, transformation: { width: Math.round(w * s), height: Math.round(h * s) } })] });
}

// ------------------------------------------------------------------------------------------ content
const words = (s) => s.replace(/[*#|]/g, " ").split(/\s+/).filter((w) => /\w/.test(w)).length;

function main() {
  fs.mkdirSync(path.join(OUT, "Figures"), { recursive: true });
  const md = fs.readFileSync(MS, "utf8");
  const parts = splitParts(md);
  const main = parts.main;
  const title = main.match(/^# (.+)$/m)[1];
  const body = md.split("<!-- BODY START -->")[1].split("<!-- BODY END -->")[0];
  const abstract = main.split("## Abstract")[1].split("**Keywords")[0];
  const keywords = main.match(/\*\*Keywords:\*\* (.+)/)[1];
  const nRefs = (main.split("## References")[1].split("## Figure Legends")[0].match(/^\d+\. /gm) || []).length;
  const counts = { abstract: words(abstract), body: words(body), refs: nRefs, tables: 3, figures: 3 };
  const sub = (s) => s.replace(/\{\{TITLE\}\}/g, title);

  // ---- title page (author identifiers appear only here, so the main file is ready for double-blind review)
  const A = META.authors;
  const sup = (k) => new TextRun({ text: String(k), superScript: true });
  const authorLine = [];
  A.forEach((a, i) => {
    if (i) authorLine.push(new TextRun({ text: ", " }));
    authorLine.push(new TextRun({ text: a.name }), sup(i + 1));
    if (a.corresponding) authorLine.push(new TextRun({ text: "*", superScript: true }));
  });
  const corr = A.find((a) => a.corresponding);
  const tp = [
    para(`**Article type:** ${META.article_type}`),
    new Paragraph({ children: [new TextRun({ text: title, bold: true, size: 28 })], spacing: { before: 240, after: 240 } }),
    para(`**Running head:** ${META.running_head} (${META.running_head.length} characters including spaces)`),
    heading("Authors"),
    new Paragraph({ children: authorLine }),
    ...A.map((a, i) => new Paragraph({ children: [sup(i + 1), new TextRun({ text: ` ${a.name}${a.degree ? ", " + a.degree : ""}; ${a.affiliation}` })] })),
    heading("ORCiD"),
    ...A.map((a) => para(`${a.name}: https://orcid.org/${a.orcid}`)),
    heading("*Corresponding Author"),
    para(corr.degree ? `${corr.name}, ${corr.degree}` : corr.name),
    para(corr.affiliation),
    para(`Address: ${META.corresponding.address}`),
    para(`Email: ${META.corresponding.email}`),
    para(`Phone: ${META.corresponding.phone}`),
    heading("Manuscript Details"),
    para(`Words in abstract: ${counts.abstract} (limit 200)`),
    para(`Words in main text (Introduction to Conclusion): ${counts.body} (limit 2000)`),
    ...(VERSION === "v1" ? [] : [para(`Words in abstract and main text together: ${counts.abstract + counts.body} (excluding references, tables, figure legends and the Supplementary Appendix)`)]),
    para(`References: ${counts.refs} (limit 40) · Tables: ${counts.tables} · Figures: ${counts.figures}`),
    para(`**Keywords:** ${keywords}`),
  ];

  // ---- main manuscript (blinded): title, abstract, keywords, text, references, figure legends
  LINK = true;
  const mainChildren = mdToChildren(main);
  LINK = false;

  // ---- tables
  const tableDocs = ["table1", "table2", "table3"].map((k) =>
    mdToChildren(parts[k], { widths: TABLE_WIDTHS[k] }).concat([]));

  // ---- review copy for colleagues: title page + text with tables and figures placed after first citation
  const legends = {};
  for (const m of main.matchAll(/^\*\*Figure (\d)\.\*\* (.+)$/gm)) legends[m[1]] = m[0];
  const placed = new Set();
  const review = [...tp, new Paragraph({ children: [new PageBreak()] })];
  LINK = true;
  const mainNoLegends = main.split("## Figure Legends")[0];
  review.push(...mdToChildren(mainNoLegends, {
    after: (b, ch) => {
      if (b.t !== "p" && b.t !== "bullet") return;
      for (const m of (b.s.match(/(Figure|Table) \d/g) || [])) {
        if (placed.has(m)) continue;
        placed.add(m);
        const [kind, n] = m.split(" ");
        if (kind === "Figure") {
          ch.push(figureImage(n));
          ch.push(new Paragraph({ children: runs(legends[n], { size: 20 }),
                                  spacing: { line: 276, after: 240 } }));
        } else {
          const k = `table${n}`;
          ch.push(...mdToChildren(parts[k], { widths: TABLE_WIDTHS[k] }));
          ch.push(new Paragraph({ children: [] }));
        }
      }
    },
  }));
  review.push(new Paragraph({ children: [new PageBreak()] }));
  review.push(...mdToChildren(sub(fs.readFileSync(JAPI("declarations"), "utf8"))));
  if (parts.supplement) {
    review.push(new Paragraph({ children: [new PageBreak()] }));
    review.push(...mdToChildren(parts.supplement));
  }

  LINK = false;
  // ---- write
  return Promise.all([
    // v1 keeps its markdown letter; from v2 the letter follows the authors' earlier JAPI covering letter and is
    // written after the blinded manuscript, whose page count it reports (cover_letter_japi.js)
    ...(VERSION === "v1" ? [write(doc(mdToChildren(sub(fs.readFileSync(JAPI("cover_letter"), "utf8")))), "01_Cover_Letter.docx")] : []),
    write(doc(tp), "02_Title_Page.docx"),
    write(doc(mainChildren), "03_Main_Manuscript_Blinded.docx"),
    write(doc(tableDocs[0]), "04_Table_1.docx"),
    write(doc(tableDocs[1]), "05_Table_2.docx"),
    write(doc(tableDocs[2]), "06_Table_3.docx"),
    write(doc(mdToChildren(sub(fs.readFileSync(JAPI("declarations"), "utf8")))), "07_Declarations.docx"),
    write(doc(mdToChildren(sub(fs.readFileSync(JAPI("sanra_checklist"), "utf8"))),
          ), "08_SANRA_Checklist.docx"),
    ...(parts.supplement ? [write(doc(mdToChildren(parts.supplement)), "09_Supplementary_Appendix.docx")] : []),
    write(doc(review), "REVIEW_COPY_with_figures_and_tables.docx"),
  ]).then(async () => {
    if (VERSION !== "v1") {
      const pages = wordPages(path.join(OUT, "03_Main_Manuscript_Blinded.docx"));
      await write(coverLetter({ title, meta: META, counts, pages, date: new Date() }), "01_Cover_Letter.docx");
      counts.manuscript_pages = pages;
    }
    for (const n of [1, 2, 3]) for (const ext of ["tif", "png"])
      fs.copyFileSync(path.join(FIG_DIR, `Figure_${n}.${ext}`), path.join(OUT, "Figures", `Figure_${n}.${ext}`));
    fs.writeFileSync(path.join(OUT, "counts.json"), JSON.stringify({ title, running_head: META.running_head, ...counts }, null, 1));
    console.log(JSON.stringify(counts));
  });
}

main();
