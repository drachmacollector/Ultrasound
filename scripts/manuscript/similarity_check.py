"""
scripts/manuscript/similarity_check.py  (local text-similarity pre-check before the official plagiarism report)

JAPI requires authors to run a plagiarism check and upload the report; JAPI also screens every submission.
The official report must come from a licensed service (iThenticate/Crossref Similarity Check, Turnitin or
DrillBit through the authors' institution). This script is a local pre-check only: it looks for word-for-word
overlap between the manuscript and the texts it is most likely to echo:
  - the abstracts of every cited article (PubMed E-utilities, by title) and arXiv abstracts for preprints,
  - full texts held locally (docs/research/background/*.pdf, the ICMR 2023 guideline text),
  - any extra .txt/.pdf files passed with --extra (for example the JAPI articles read while drafting).

Method: lower-case word tokens; every run of N consecutive words (default 8) in the manuscript that also occurs
in a source is marked; marked words are merged into spans. Reported: the share of manuscript words inside a
matched span (references section excluded, as similarity services do by default) and every span with its source.

Usage (repo root):
  python scripts/manuscript/similarity_check.py --manuscript docs/research/manuscript/JAPI_submission_v1.md \
      --out submission/JAPI_draft_v1/Similarity_precheck_report.md [--extra <dir-or-file> ...] [--n 8]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

CACHE = Path("results/cache/similarity_sources")
UA = {"User-Agent": "manuscript-similarity-precheck/1.0"}
ARXIV = {"Shortcut learning in deep neural networks": "2004.07780",
         "Sanity checks for saliency maps": "1810.03292",
         "FetalCLIP": "2502.14807"}


def tokens(text: str) -> list[str]:
    text = text.lower().replace("’", "'")
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text)


def shingles(tok: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tok[i:i + n]) for i in range(len(tok) - n + 1)}


def matched_spans(doc: list[str], source_sh: dict[str, set], n: int) -> tuple[list[bool], list[tuple[int, int, str]]]:
    """Mark doc words covered by any n-gram found in a source; return the mask and merged (start, end, source) spans."""
    mask = [False] * len(doc)
    hits: list[tuple[int, str]] = []
    for i in range(len(doc) - n + 1):
        g = tuple(doc[i:i + n])
        for name, sh in source_sh.items():
            if g in sh:
                hits.append((i, name))
                for j in range(i, i + n):
                    mask[j] = True
                break
    spans: list[tuple[int, int, str]] = []
    for i, name in hits:
        if spans and i <= spans[-1][1] and spans[-1][2] == name:
            spans[-1] = (spans[-1][0], i + n, name)
        else:
            spans.append((i, i + n, name))
    return mask, spans


def _get(url: str) -> str:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
        return r.read().decode("utf-8", "replace")


def pubmed_abstract(title: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "_", title.lower())[:80]
    f = CACHE / f"pm_{key}.txt"
    if f.exists():
        return f.read_text(encoding="utf-8")
    words = [w for w in re.findall(r"[A-Za-z0-9]+", title) if len(w) > 3][:10]   # quoted phrases often miss
    q = urllib.parse.quote(" AND ".join(f"{w}[ti]" for w in words))
    ids = json.loads(_get(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json&term={q}"))
    ids = ids["esearchresult"]["idlist"]
    time.sleep(0.4)
    if not ids:   # retry with the first five words (indexing of hyphens and symbols varies)
        q = urllib.parse.quote(" AND ".join(f"{w}[ti]" for w in words[:5]))
        ids = json.loads(_get(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json&term={q}"))
        ids = ids["esearchresult"]["idlist"][:1]
        time.sleep(0.4)
    text = ""
    if ids:
        text = _get(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id={ids[0]}&rettype=abstract&retmode=text")
        time.sleep(0.4)
    f.write_text(text, encoding="utf-8")
    return text


def arxiv_abstract(arxiv_id: str) -> str:
    f = CACHE / f"arxiv_{arxiv_id}.txt"
    if f.exists():
        return f.read_text(encoding="utf-8")
    xml = _get(f"https://export.arxiv.org/api/query?id_list={arxiv_id}")
    m = re.search(r"<summary>(.*?)</summary>", xml, re.S)
    text = m.group(1) if m else ""
    f.write_text(text, encoding="utf-8")
    return text


def pdf_text(p: Path) -> str:
    out = subprocess.run(["pdftotext", "-q", str(p), "-"], capture_output=True)
    return out.stdout.decode("utf-8", "replace")


def ref_titles(md: str) -> list[str]:
    refs = md.split("## References")[1].split("## Figure Legends")[0]
    titles = []
    for line in re.findall(r"^\d+\. (.+)$", refs, re.M):
        parts = [p.strip() for p in line.split(". ")]
        if len(parts) > 1:
            titles.append(parts[1].rstrip("."))
    return titles


def manuscript_text(md: str) -> str:
    md = re.sub(r"<!--.*?-->", " ", md, flags=re.S)
    main, _, rest = md.partition("## References")
    legends = rest.split("## Figure Legends", 1)[1] if "## Figure Legends" in rest else ""
    return main + "\n" + legends   # references section excluded


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manuscript", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    md = Path(a.manuscript).read_text(encoding="utf-8")

    sources: dict[str, str] = {}
    for t in ref_titles(md):
        arx = next((v for k, v in ARXIV.items() if k.lower() in t.lower()), None)
        try:
            txt = arxiv_abstract(arx) if arx else pubmed_abstract(t)
        except Exception as e:  # noqa: BLE001  (network failure: report, do not hide)
            txt = ""
            print(f"could not fetch: {t[:60]} ({e})")
        sources[f"abstract: {t[:70]}"] = txt
    local = list(Path("docs/research/background").glob("*.pdf")) + [Path("docs/research/background/ICMR_AI_Ethics_2023.txt")]
    for x in a.extra:
        p = Path(x)
        local += sorted(p.glob("*.pdf")) + sorted(p.glob("*.txt")) if p.is_dir() else [p]
    for p in local:
        if p.exists():
            sources[f"full text: {p.name}"] = pdf_text(p) if p.suffix.lower() == ".pdf" else p.read_text(encoding="utf-8", errors="replace")

    doc = tokens(manuscript_text(md))
    sh = {k: shingles(tokens(v), a.n) for k, v in sources.items() if v.strip()}
    mask, spans = matched_spans(doc, sh, a.n)
    share = 100 * sum(mask) / max(len(doc), 1)
    empty = [k for k, v in sources.items() if not v.strip()]

    L = ["# Local similarity pre-check (not the official plagiarism report)", "",
         f"Manuscript: `{a.manuscript}` ({len(doc)} words checked; references section excluded).",
         f"Method: shared runs of {a.n} or more consecutive words with {len(sh)} source texts "
         "(abstracts of all cited articles, local full texts, the ICMR 2023 guideline and the JAPI articles read while drafting).", "",
         f"**Words inside a matched run: {sum(mask)} of {len(doc)} ({share:.1f}%).**", ""]
    if spans:
        L += ["| # | matched words | source | text |", "|---|---|---|---|"]
        for k, (s, e, name) in enumerate(spans, 1):
            L.append(f"| {k} | {e - s} | {name} | {' '.join(doc[s:e])} |")
    else:
        L.append("No run of shared words of this length was found.")
    if empty:
        L += ["", "Sources that could not be retrieved (not checked): " + "; ".join(empty)]
    L += ["", "This is a pre-check. JAPI requires the authors' own report from a recognised service "
          "(e.g. iThenticate, Turnitin or DrillBit through the institution's library) to be uploaded with the submission."]
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{share:.1f}% of {len(doc)} words in matched runs; {len(spans)} spans; wrote {a.out}")


if __name__ == "__main__":
    main()
