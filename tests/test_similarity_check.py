"""scripts/manuscript/similarity_check.py: hand-checked shared-run detection."""
from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("simchk", Path("scripts/manuscript/similarity_check.py"))
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)  # type: ignore[union-attr]


def test_tokens_lowercase_and_apostrophes() -> None:
    assert sc.tokens("The Sonologist’s View, 95%!") == ["the", "sonologist's", "view", "95"]


def test_shared_run_of_four() -> None:
    # doc: a b c d e f ; source contains "b c d e" -> with n=3 the 3-grams (b c d), (c d e) hit -> words b..e marked
    doc = list("abcdef")
    src = {"s": sc.shingles(list("xbcdey"), 3)}
    mask, spans = sc.matched_spans(doc, src, 3)
    assert mask == [False, True, True, True, True, False]
    assert spans == [(1, 5, "s")]


def test_no_match_below_n() -> None:
    doc = list("abcdef")
    src = {"s": sc.shingles(list("abxdef"), 3)}   # only (d e f) shared
    mask, spans = sc.matched_spans(doc, src, 3)
    assert sum(mask) == 3 and spans == [(3, 6, "s")]
