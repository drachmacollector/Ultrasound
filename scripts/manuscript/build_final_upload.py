"""
scripts/manuscript/build_final_upload.py

Splits the co-authors' approved file (submission/JAPI final submission/JAPI Review.docx) into the separate files the
JAPI portal asks for, and rebuilds the supporting files for the final author list. The manuscript wording, tables and
legends are copied from JAPI Review.docx without any change; `verify()` fails if a single paragraph differs.
Contact details are read from Authorship_form.docx, so none are stored in the repository.

Needs python-docx (not in the study environment) and node with scripts/manuscript/node_modules.
Two sets are written: "Upload to JAPI portal" (superscript citations, as JAPI prints them) and "Bracketed citations"
(the same manuscript, supplement and review file with [n] citations, as JAPI's Instruction to Contributors asks).
Usage: python scripts/manuscript/build_final_upload.py [--date 2026-12-28]   (no date: a blank line on the letters)
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import re
import shutil
import subprocess
from pathlib import Path

import docx
import docx.shared
from docx.oxml.ns import qn

FINAL = Path("submission/JAPI final submission")
REVIEW = FINAL / "JAPI Review.docx"
V2 = Path("submission/JAPI_draft_v2")
OUT = FINAL / "Upload to JAPI portal"
BRACKETS = FINAL / "Bracketed citations"
REPO = "https://github.com/drachmacollector/Ultrasound"
# why the article suits JAPI (second version of the cover letter)
FIT = ("We believe the article will be useful to the readers of your journal. Physicians in Indian medical intensive care "
       "units increasingly scan critically ill pregnant patients at the bedside, and the Indian Council of Medical Research "
       "guideline of 2023 expects artificial intelligence tools to be validated at each hospital that uses them. The "
       "article explains in plain clinical language why such tools can fail on unfamiliar machines, and gives physicians "
       "ten questions for the vendor, a seven-step local trial and the number of scans it needs.")
CREDIT = {  # Nakul Bhadade's and Rakesh Bhadade's roles as described by the first author; the others as certified on the forms
    "Nakul Bhadade": "Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, "
                     "Visualization, Writing – original draft.",
    "Rakesh Bhadade": "Supervision (medical guidance), Writing – review and editing."}
CREDIT_OTHER = "Writing – review and editing (clinical review of the manuscript)."
RUNNING_HEAD = "Artificial Intelligence for Fetal Ultrasound"

NAIR = "Topiwala National Medical College and BYL Nair Charitable Hospital, Mumbai, Maharashtra, India"
# order, degrees and posts as in OA_License_Agreement.docx (abbreviations written out)
AUTHORS = [
    dict(name="Nakul Bhadade", honorific="", degree="", orcid="0009-0000-0011-6212",
         affiliation="B.Tech Student (Third Year), Computer Science and Engineering, Indian Institute of Information "
                     "Technology, Nagpur, Maharashtra, India"),
    dict(name="Nikhil Balankhe", honorific="Dr", degree="MBBS, MD, FICP, FRCP London", orcid=None,
         affiliation="Director, Department of Medicine and Critical Care, Viveka Hospital, Nagpur, Maharashtra, India"),
    dict(name="Rakesh Bhadade", honorific="Dr", degree="MBBS, MD, FICP, FRCP London", orcid="0000-0002-8567-3356",
         corresponding=True, affiliation=f"Additional Professor, Department of Medicine, {NAIR}"),
    dict(name="Swapna Khanzode", honorific="Dr", degree="MBBS, DNB, IDCC (Critical Care), FIDM", orcid=None,
         affiliation="Consultant, Medicine and Critical Care, Wockhardt Hospital, Nagpur, Maharashtra, India"),
    dict(name="Rosemarie de Souza", honorific="Dr", degree="MBBS, MD, FICP", orcid="0000-0002-0111-0389",
         affiliation="Professor, Internal Medicine, ESIC Medical College, Mumbai, Maharashtra, India"),
    dict(name="Minal Harde", honorific="Dr", degree="MBBS, MD, DNB, FIRA", orcid="0000-0003-3393-5091",
         affiliation=f"Additional Professor, Department of Anaesthesiology, {NAIR}"),
]
CORR = next(a for a in AUTHORS if a.get("corresponding"))
ORCID_GAP = "[ORCiD to be added]"


def text(el) -> str:
    return "".join(t.text or "" for t in el.iter(qn("w:t")))


def contact() -> dict:
    lines = [p.text.strip() for p in docx.Document(FINAL / "Authorship_form.docx").paragraphs]
    get = lambda key: next(l.split(":", 1)[1].strip() for l in lines if l.lower().startswith(key))
    return {"address": get("postal address"), "email": get("email"), "phone": f"+91 {get('phone')}"}


def save(d, name: str) -> Path:
    """Save without personal metadata (the manuscript is reviewed double-blind)."""
    c = d.core_properties
    c.author = c.last_modified_by = "Authors"
    c.title = c.subject = c.comments = c.keywords = c.category = ""
    c.revision = 1
    p = OUT / name
    d.save(p)
    return p


def subset(keep) -> "docx.document.Document":
    """JAPI Review.docx with only the body elements for which keep(index, element) is true."""
    d = docx.Document(REVIEW)
    body = d.element.body
    for i, el in enumerate(list(body)):
        if el.tag != qn("w:sectPr") and not keep(i, el):
            body.remove(el)
    used = set(re.findall(r'r:(?:embed|id|link)="(rId\d+)"', body.xml))
    for rid, rel in list(d.part.rels.items()):
        if rel.reltype.endswith("/image") and rid not in used:
            d.part.rels.pop(rid)
    return d


def split_review() -> dict:
    els = [e for e in docx.Document(REVIEW).element.body]
    txt = [text(e) for e in els]
    is_fig = [bool(list(e.iter(qn("a:blip")))) for e in els]
    is_leg = [bool(re.match(r"Figure \d\. ", t)) for t in txt]
    title_at = {n: next(i for i, t in enumerate(txt) if t.startswith(f"Table {n}: ")) for n in (1, 2, 3)}
    tables = {n: {i, i + 1, i + 2} for n, i in title_at.items()}          # title, table, footnote
    for n, i in title_at.items():
        assert els[i + 1].tag == qn("w:tbl"), f"Table {n}"
    in_tables = set().union(*tables.values())

    d = subset(lambda i, e: not is_fig[i] and i not in in_tables)
    body = d.element.body
    legends = [e for e in body if re.match(r"Figure \d\. ", text(e))]
    ref_head = next(e for e in body if text(e).strip() == "References")
    head = copy.deepcopy(ref_head)
    ts = list(head.iter(qn("w:t")))
    ts[0].text = "Figure Legends"
    for t in ts[1:]:
        t.text = ""
    sect = body.find(qn("w:sectPr"))
    sect.addprevious(head)
    fmt = docx.text.paragraph.Paragraph(head, d._body).paragraph_format
    fmt.page_break_before, fmt.space_before = True, 0                          # legends on their own page
    for e in legends:
        sect.addprevious(e)
    save(d, "03_Main_Manuscript_Blinded.docx")
    for n, idx in tables.items():
        save(subset(lambda i, e: i in idx), f"0{3 + n}_Table_{n}.docx")

    wc = lambda s: len([w for w in s.split() if re.search(r"[A-Za-z0-9]", w)])        # the rule used for v1 and v2
    a, b, r = txt.index("Abstract"), txt.index("Introduction"), txt.index("References")
    main = [t for i, t in enumerate(txt[b + 1:r], b + 1) if i not in in_tables and not is_leg[i] and not is_fig[i]]
    # headings are single paragraphs, counted as before
    return {"title": txt[0], "keywords": txt[a + 2].split(":", 1)[1].strip(), "abstract": wc(txt[a + 1]),
            "body": wc("\n".join(main)), "refs": len([t for t in txt[r + 1:] if re.match(r"\d+\. ", t)]),
            "tables": 3, "figures": sum(is_fig)}


# ------------------------------------------------------------------------------------------- supporting files
def set_text(p, s: str) -> None:
    """Replace a paragraph's text, keeping its first run's look (or its bold label and the run after it)."""
    if len(p.runs) > 1 and p.runs[0].bold and p.runs[0].text.endswith(":"):
        p.runs[1].text = " " + s
        rest = p.runs[2:]
    else:
        p.runs[0].text = s
        rest = p.runs[1:]
    for r in rest:
        r._r.getparent().remove(r._r)


def add_after(p, runs):
    new = copy.deepcopy(p._p)
    for r in list(new):
        if r.tag != qn("w:pPr"):
            new.remove(r)
    p._p.addnext(new)
    q = docx.text.paragraph.Paragraph(new, p._parent)
    q.paragraph_format.keep_with_next = q.paragraph_format.space_before = None      # do not inherit heading layout
    for s, bold, sup in runs:
        r = q.add_run(s)
        r.bold = bold or None
        r.font.superscript = sup or None
    return q


def section(d, start: str, end: str | None):
    """Paragraphs between two heading paragraphs."""
    ps = d.paragraphs
    i = next(k for k, p in enumerate(ps) if p.text.strip() == start)
    j = next(k for k, p in enumerate(ps) if p.text.strip() == end) if end else len(ps)
    return ps[i], ps[i + 1:j]


def fill(d, start, end, rows) -> None:
    head, old = section(d, start, end)
    for p in old:
        p._p.getparent().remove(p._p)
    at = head
    for runs in rows:
        at = add_after(at, runs)


def orcid_rows():
    return [[(f"{a['name']}: " + (f"https://orcid.org/{a['orcid']}" if a["orcid"] else ORCID_GAP), False, False)]
            for a in AUTHORS]


def title_page(m: dict, c: dict) -> None:
    d = docx.Document(V2 / "02_Title_Page.docx")
    set_text(d.paragraphs[1], m["title"])
    line, affs = [], []
    for n, a in enumerate(AUTHORS, 1):
        line += [(", " if n > 1 else "", False, False), (a["name"], False, False),
                 (f"{n}" + ("*" if a.get("corresponding") else ""), False, True)]
        affs.append([(str(n), False, True),
                     (f" {a['name']}{', ' + a['degree'] if a['degree'] else ''}; {a['affiliation']}", False, False)])
    fill(d, "Authors", "ORCiD", [[r for r in line if r[0]], *affs])
    fill(d, "ORCiD", "*Corresponding Author", orcid_rows())
    fill(d, "*Corresponding Author", "Manuscript Details",
         [[(s, False, False)] for s in (f"Dr {CORR['name']}", CORR["affiliation"], f"Address: {c['address']}",
                                        f"Email: {c['email']}", f"Phone: {c['phone']}")])
    fill(d, "Manuscript Details", None, [
        [(f"Words in abstract: {m['abstract']} (limit 200)", False, False)],
        [(f"Words in main text (Introduction to Conclusion): {m['body']} (limit 2000), excluding references, tables, "
          "figure legends and the Supplementary Appendix", False, False)],
        [(f"References: {m['refs']} (limit 40) · Tables: {m['tables']} · Figures: {m['figures']}", False, False)],
        [("Keywords:", True, False), (" " + m["keywords"], False, False)]])
    save(d, "02_Title_Page_INCOMPLETE.docx")


def declarations(m: dict) -> None:
    d = docx.Document(V2 / "07_Declarations.docx")
    for p in d.paragraphs:
        if p.text.startswith("Manuscript title:"):
            set_text(p, m["title"])
        elif "[Authors to confirm" in p.text:                                  # note to ourselves, not a declaration
            set_text(p, p.text.split(" [Authors to confirm")[0])
        elif "[public repository link" in p.text:
            set_text(p, p.text.replace("[public repository link to be added before submission]", REPO))
    one = lambda s: [[(s, False, False)]]
    # the four "none" statements repeat what the co-authors ticked on the signed forms
    fill(d, "Conflict of Interest", "Source of Support (Funding)", one("The authors declare no conflict of interest."))
    fill(d, "Source of Support (Funding)", "Author Contributions (CRediT)", one("None. No funding was received for this work."))
    fill(d, "Author Contributions (CRediT)", "Acknowledgements",
         [[(f"{a['name']}: {CREDIT.get(a['name'], CREDIT_OTHER)}", False, False)] for a in AUTHORS]
         + [[("All authors approved the final version and agree to be accountable for the work.", False, False)]])
    fill(d, "Acknowledgements", "Artificial Intelligence Declaration", one("None."))
    fill(d, "Previous Presentation", "ORCiD", one("None."))
    fill(d, "ORCiD", None, orcid_rows())
    save(d, "07_Declarations_INCOMPLETE.docx")


def checklist_and_supplement(m: dict) -> None:
    d = docx.Document(V2 / "08_SANRA_Checklist.docx")
    for p in list(d.paragraphs):
        if p.text.startswith("Manuscript title:"):
            set_text(p, m["title"])
        elif p.text.startswith("[Authors to review"):
            p._p.getparent().remove(p._p)
    widths = (700, 2300, 4826, 1200)                                          # equal columns squeezed the long one
    for g, w in zip(d.tables[0]._tbl.tblGrid.iter(qn("w:gridCol")), widths):
        g.set(qn("w:w"), str(w))
    for row in d.tables[0].rows:
        for cell, w in zip(row.cells, widths):
            cell.width = docx.shared.Twips(w)
    save(d, "08_SANRA_Checklist.docx")
    d = docx.Document(V2 / "09_Supplementary_Appendix.docx")
    own = json.loads(Path("results/json/E15_own_hospital.json").read_text(encoding="utf-8"))["sets"]["standard_views"]
    ci = lambda o: f"{own[o]['point']:.1f} (95% CI {own[o]['lo']:.1f} to {own[o]['hi']:.1f})"
    for p in list(d.paragraphs):
        if "technical details requested by reviewers" in p.text:
            set_text(p, p.text.replace("technical details requested by reviewers", "technical details of the audit"))
        elif p.text.startswith("African centres."):
            q = copy.deepcopy(p._p)
            p._p.addprevious(q)
            q = docx.text.paragraph.Paragraph(q, p._parent)
            for r in q.runs[1:]:
                r._r.getparent().remove(r._r)
            q.runs[0].text = "Own hospital."
            q.add_run(" The test set of the training hospital includes images that are not standard views; the external sets "
                      f"do not. On its {own['correct']['n_images']:,} standard views alone, the typically built model was "
                      f"correct in {ci('correct')} per 100, declined {ci('declined')} and gave the wrong anatomy for "
                      f"{ci('wrong_anatomy')} (exploratory).").bold = None
    save(d, "09_Supplementary_Appendix.docx")


def cover_letter(m: dict, c: dict, pages: int | None, date: dt.date | None, name: str, fit: str = "") -> None:
    arg = dict(title=m["title"], counts=m, pages=pages, date=date and date.isoformat() + "T12:00:00", out=str(OUT / name), fit=fit,
               meta=dict(article_type="Review Article (Narrative Review)", corresponding=c, authors=AUTHORS))
    js = ("const {Packer}=require('./scripts/manuscript/node_modules/docx');"
          "const {coverLetter}=require('./scripts/manuscript/cover_letter_japi.js');"
          "const a=JSON.parse(require('fs').readFileSync(0,'utf8'));a.date=a.date&&new Date(a.date);"
          "Packer.toBuffer(coverLetter(a)).then(b=>require('fs').writeFileSync(a.out,b));")
    subprocess.run(["node", "-e", js], input=json.dumps(arg), text=True, encoding="utf-8", check=True)


def is_cite(el) -> bool:
    """A superscript run (or the link around one) holding part of a citation such as 5-11."""
    rs = [el] if el.tag == qn("w:r") else list(el.iter(qn("w:r"))) if el.tag == qn("w:hyperlink") else []
    sup = [v for r in rs for v in r.iter(qn("w:vertAlign")) if v.get(qn("w:val")) == "superscript"]
    return bool(sup) and bool(re.fullmatch(r"[\d,\-]+", text(el)))


def bracket(path: Path) -> int:
    """Turn 'text.^1,2^' into 'text [1,2].' throughout a file; the links to the references are kept."""
    d = docx.Document(path)
    n = 0
    for p in d.element.body.iter(qn("w:p")):
        kids = [k for k in p if k.tag in (qn("w:r"), qn("w:hyperlink"))]
        i = 0
        while i < len(kids):
            if not is_cite(kids[i]):
                i += 1
                continue
            j = i
            while j < len(kids) and is_cite(kids[j]):
                j += 1
            group, before = kids[i:j], [t for k in kids[:i] for t in k.iter(qn("w:t")) if t.text][-1]
            stop = before.text.endswith(".")
            before.text = (before.text[:-1] if stop else before.text) + " "
            before.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            for el in group:
                for v in list(el.iter(qn("w:vertAlign"))):
                    v.getparent().remove(v)
            ts = [t for el in group for t in el.iter(qn("w:t"))]
            ts[0].text = "[" + ts[0].text
            ts[-1].text += "]" + ("." if stop else "")
            n += 1
            i = j
    c = d.core_properties
    c.author = c.last_modified_by = "Authors"
    d.save(path)
    return n


def bracketed_set() -> None:
    BRACKETS.mkdir(exist_ok=True)
    for src in (OUT / "03_Main_Manuscript_Blinded.docx", OUT / "09_Supplementary_Appendix.docx", REVIEW):
        dst = BRACKETS / f"{src.stem}_bracketed.docx"
        shutil.copy2(src, dst)
        n = bracket(dst)
        a, b = (re.sub(r"[\[\]. ]", "", "".join(text(p) for p in docx.Document(x).element.body.iter(qn("w:p"))))
                for x in (src, dst))
        assert a == b, f"{dst.name}: wording changed"
        print(f"{dst.name}: {n} citation groups in brackets, wording unchanged")


def word_pages(path: Path) -> int | None:
    r = subprocess.run(["powershell", "-NoProfile", "-File", "scripts/manuscript/count_pages.ps1", str(path)],
                       capture_output=True, text=True, timeout=90)
    n = re.findall(r"\d+", r.stdout)
    return int(n[-1]) if n else None


def verify() -> None:
    """Every paragraph and table of JAPI Review.docx appears once, unchanged, in the split files."""
    grab = lambda p: [e.xml if e.tag == qn("w:tbl") else text(e) for e in docx.Document(p).element.body
                      if e.tag != qn("w:sectPr") and text(e).strip()]
    want = sorted(grab(REVIEW))
    got = sorted(x for f in ("03_Main_Manuscript_Blinded", "04_Table_1", "05_Table_2", "06_Table_3")
                 for x in grab(OUT / f"{f}.docx") if x != "Figure Legends")
    assert want == got, "split files differ from JAPI Review.docx"
    print(f"verified: {len(want)} paragraphs and tables identical to JAPI Review.docx")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=dt.date.fromisoformat, default=None)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    m, c = split_review(), contact()
    verify()
    title_page(m, c)
    declarations(m)
    checklist_and_supplement(m)
    pages = word_pages(OUT / "03_Main_Manuscript_Blinded.docx")
    cover_letter(m, c, pages, a.date, "01_Cover_Letter.docx")
    cover_letter(m, c, pages, a.date, "01_Cover_Letter_why_JAPI.docx", FIT)
    bracketed_set()
    (OUT / "Figures").mkdir(exist_ok=True)
    for f in sorted((V2 / "Figures").iterdir()):
        shutil.copy2(f, OUT / "Figures" / f.name)
    print({**m, "pages": pages})


if __name__ == "__main__":
    main()
