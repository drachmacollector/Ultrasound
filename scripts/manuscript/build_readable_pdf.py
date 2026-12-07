"""Reader-friendly PDF of the JAPI draft (not the submission format).

Same content as the submission files: title page, abstract, main text with each figure and
table placed after the paragraph that first cites it, references and declarations. Only
typography and layout differ: 10.5 pt serif text, 1.5 line spacing, styled headings,
shaded abstract and take-home boxes, ruled tables, figures with captions beside the text.

Usage (repo root):
    python scripts/manuscript/build_readable_pdf.py [--out submission/JAPI_draft_v1/JAPI_draft_v1_review_copy.pdf]

Needs Microsoft Edge (or Chrome) for HTML -> PDF.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[2]
MANUSCRIPT = ROOT / "docs/research/manuscript/JAPI_submission_v1.md"
DECLARATIONS = ROOT / "docs/research/manuscript/japi/declarations.md"
META = ROOT / "scripts/manuscript/japi_meta.json"
FIG_DIR = ROOT / "results/figures/japi"
BROWSERS = [
    Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
    Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe"),
    Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
]

CSS = """
@page { size: A4; margin: 20mm 20mm 22mm 20mm;
  @bottom-center { content: counter(page) " / " counter(pages); font: 9pt 'Segoe UI', Arial, sans-serif; color: #6b7280; } }
@page :first { @bottom-center { content: none; } }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: Cambria, 'Times New Roman', serif; font-size: 10.5pt; line-height: 1.55;
  color: #1f2328; margin: 0; hyphens: auto; }
p { margin: 0 0 0.75em 0; text-align: left; }
h1, h2, h3, .sans { font-family: 'Segoe UI', Arial, sans-serif; }
.titlepage { page-break-after: always; padding-top: 18mm; }
.kicker { text-transform: uppercase; letter-spacing: .08em; font: 600 9pt 'Segoe UI', Arial, sans-serif; color: #0f5c8a; }
.titlepage h1 { font-size: 21pt; line-height: 1.25; margin: 8px 0 18px 0; color: #10233a; font-weight: 650; }
.authors { font: 12pt 'Segoe UI', Arial, sans-serif; margin-bottom: 10px; }
.affil { font: 9.5pt/1.5 'Segoe UI', Arial, sans-serif; color: #374151; margin: 0 0 4px 0; }
.meta { margin-top: 22px; border-top: 1px solid #d1d5db; padding-top: 12px; font: 9.5pt/1.6 'Segoe UI', Arial, sans-serif; color: #374151; }
.meta b { color: #10233a; }
h2 { font-size: 13pt; color: #0f5c8a; margin: 1.6em 0 .5em 0; padding-bottom: 3px; border-bottom: 1.5px solid #cfe0ec;
  page-break-after: avoid; break-after: avoid; }
h3 { font-size: 11pt; color: #10233a; margin: 1.2em 0 .4em 0; page-break-after: avoid; }
p strong:first-child { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10pt; color: #10233a; }
.abstract { background: #f3f7fa; border-left: 4px solid #0f5c8a; padding: 12px 16px 6px 16px; margin: 0 0 14px 0; }
.abstract h2 { margin-top: 0; border: none; }
.keywords { font: 9.5pt 'Segoe UI', Arial, sans-serif; color: #374151; margin-bottom: 8px; }
.takehome { background: #fff8e6; border: 1px solid #f0d58c; border-radius: 6px; padding: 4px 16px 6px 16px; margin: 10px 0 14px 0;
  page-break-inside: avoid; }
.takehome h2 { border: none; color: #8a5a00; margin-top: 10px; }
ul { padding-left: 1.3em; margin: 0 0 .8em 0; }
li { margin-bottom: .35em; }
figure { margin: 14px 0 18px 0; page-break-inside: avoid; break-inside: avoid; }
figure img { width: 100%; display: block; border: 1px solid #e5e7eb; }
figure.narrow img { width: 78%; margin: 0 auto; }
figcaption { font: 8.8pt/1.45 'Segoe UI', Arial, sans-serif; color: #374151; margin-top: 6px; }
figcaption b { color: #10233a; }
.tablewrap { margin: 14px 0 18px 0; }
.tablewrap .tcap { font: 600 9.5pt 'Segoe UI', Arial, sans-serif; color: #10233a; margin-bottom: 6px; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; font: 8.8pt/1.4 'Segoe UI', Arial, sans-serif; }
thead { display: table-header-group; }
th { background: #10233a; color: #fff; text-align: left; padding: 6px 7px; font-weight: 600; vertical-align: bottom; }
td { padding: 5px 7px; border-bottom: 1px solid #e5e7eb; vertical-align: top; }
tbody tr:nth-child(even) td { background: #f7f9fb; }
tr { page-break-inside: avoid; break-inside: avoid; }
.tnote { font: 8.5pt/1.4 'Segoe UI', Arial, sans-serif; color: #4b5563; margin-top: 6px; }
.refs ol { font-size: 9pt; line-height: 1.45; padding-left: 1.8em; }
.refs li { margin-bottom: .3em; }
.declarations { page-break-before: always; font-size: 9.8pt; }
.declarations h2 { font-size: 11.5pt; }
.declarations h1 { font-size: 15pt; color: #10233a; }
.placeholder { background: #fff3c4; }
.figlabel { font-weight: 700; }
"""


def minus(s: str) -> str:
    return re.sub(r"(^|[\s(])-(?=\d)", lambda m: m.group(1) + "\u2212", s)


def md(s: str, highlight: bool = False) -> str:
    out = markdown.markdown(minus(s), extensions=["tables"])
    if not highlight:
        return out
    # highlight manual placeholders such as [to be completed] (not numeric citations)
    return re.sub(r"\[([^\]\d][^\]]*)\]", r'<span class="placeholder">[\1]</span>', out)


def split_parts(text: str) -> dict[str, str]:
    parts, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"<!-- PART: (\w+) -->", line)
        if m:
            cur = m.group(1)
            parts[cur] = []
            continue
        if cur:
            parts[cur].append(line)
    return {k: "\n".join(v) for k, v in parts.items()}


def blocks(text: str) -> list[str]:
    return [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip() and not b.strip().startswith("<!--")]


def table_html(part: str) -> str:
    bl = blocks(part)
    cap = re.sub(r"^## ", "", bl[0])
    tbl = next(b for b in bl if b.startswith("|"))
    notes = [b for b in bl[1:] if not b.startswith("|")]
    out = f'<div class="tablewrap"><div class="tcap">{html.escape(minus(cap))}</div>{md(tbl)}'
    out += "".join(f'<div class="tnote">{md(n)[3:-4]}</div>' for n in notes)
    return out + "</div>"


def figure_html(n: str, legend: str) -> str:
    img = (FIG_DIR / f"Figure_{n}.png").as_uri()
    cls = ' class="narrow"' if n == "2" else ""
    leg = md(legend)[3:-4]
    return f'<figure{cls}><img src="{img}" alt="Figure {n}"><figcaption>{leg}</figcaption></figure>'


def build_html() -> str:
    text = MANUSCRIPT.read_text(encoding="utf-8")
    meta = json.loads(META.read_text(encoding="utf-8"))
    parts = split_parts(text)
    main = parts["main"]
    title = re.search(r"^# (.+)$", main, re.M).group(1)
    abstract = main.split("## Abstract")[1].split("**Keywords")[0].strip()
    keywords = re.search(r"\*\*Keywords:\*\* (.+)", main).group(1)
    body = main.split("<!-- BODY START -->")[1].split("<!-- BODY END -->")[0]
    refs = main.split("## References")[1].split("## Figure Legends")[0]
    legends = {m.group(1): m.group(0) for m in re.finditer(r"^\*\*Figure (\d)\.\*\* .+$", main, re.M)}

    # title page
    A = meta["authors"]
    names = ", ".join(f"{a['name']}<sup>{i + 1}{'*' if a.get('corresponding') else ''}</sup>" for i, a in enumerate(A))
    affils = "".join(
        f'<p class="affil"><sup>{i + 1}</sup> {html.escape(a["name"])}'
        f'{", " + html.escape(a["degree"]) if a.get("degree") else ""}; {html.escape(a["affiliation"])}'
        f' &middot; ORCiD <a href="https://orcid.org/{a["orcid"]}">{a["orcid"]}</a></p>' for i, a in enumerate(A))
    corr = next(a for a in A if a.get("corresponding"))
    c = meta["corresponding"]
    tp = (f'<section class="titlepage"><div class="kicker">{html.escape(meta["article_type"])} &middot; Draft for review</div>'
          f"<h1>{html.escape(title)}</h1><div class='authors'>{names}</div>{affils}"
          f'<div class="meta"><b>*Corresponding author:</b> {html.escape(corr["name"])}, {html.escape(c["address"])}; '
          f'email {html.escape(c["email"])}; phone {html.escape(c["phone"])}<br>'
          f'<b>Running head:</b> {html.escape(meta["running_head"])}<br>'
          f"<b>Keywords:</b> {html.escape(keywords)}</div></section>")
    tp = re.sub(r"\[([^\]\d][^\]]*)\]", r'<span class="placeholder">[\1]</span>', tp)

    out = [tp, f'<div class="abstract"><h2>Abstract</h2>{md(abstract)}</div>']
    placed: set[str] = set()
    sections = re.split(r"(?m)^(?=## )", body)
    for sec in sections:
        if not sec.strip():
            continue
        is_take = sec.startswith("## Take-home")
        chunk = []
        for b in blocks(sec):
            chunk.append(md(b))
            if b.startswith("#"):
                continue
            for m in re.findall(r"(Figure|Table) (\d)", b):
                key = f"{m[0]} {m[1]}"
                if key in placed:
                    continue
                placed.add(key)
                chunk.append(figure_html(m[1], legends[m[1]]) if m[0] == "Figure" else table_html(parts[f"table{m[1]}"]))
        html_sec = "".join(chunk)
        out.append(f'<div class="takehome">{html_sec}</div>' if is_take else html_sec)
    out.append(f'<section class="refs"><h2>References</h2>{md(refs)}</section>')
    decl = DECLARATIONS.read_text(encoding="utf-8").replace("{{TITLE}}", title)
    out.append(f'<section class="declarations">{md(decl, highlight=True)}</section>')
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
            f"<style>{CSS}</style></head><body>{''.join(out)}</body></html>")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="submission/JAPI_draft_v1/JAPI_draft_v1_review_copy.pdf")
    ap.add_argument("--keep-html", action="store_true")
    a = ap.parse_args()
    out = (ROOT / a.out).resolve()
    browser = next((b for b in BROWSERS if b.exists()), None)
    if browser is None:
        raise SystemExit("Edge or Chrome not found")
    with tempfile.TemporaryDirectory() as td:
        h = Path(td) / "review_copy.html"
        h.write_text(build_html(), encoding="utf-8")
        if a.keep_html:
            shutil.copy(h, out.with_suffix(".html"))
        subprocess.run([str(browser), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={Path(td) / 'profile'}", f"--print-to-pdf={out}", h.as_uri()],
                       check=True, timeout=180, capture_output=True)
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
