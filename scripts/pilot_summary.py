"""
scripts/pilot_summary.py  (R8 O3: summarise a hospital's local "silent pilot" of an AI view classifier)

A silent pilot runs the AI on the hospital's own scans without showing its output to the sonologist; the sonologist's
view label is the reference. Fill one row per scan in the scoring sheet
(docs/research/pilot/silent_pilot_scoring_sheet.csv) and run:

    python scripts/pilot_summary.py --sheet my_pilot.csv [--min-correct 90] [--max-wrong 2]

Required columns:  scan_id (local code, NOT a patient identifier), machine, true_view, ai_output
Optional columns:  calipers_on_frame (yes/no), image_quality (good/acceptable/poor)

Each scan is classified as
  correct        ai_output == true_view
  declined       ai_output is a "decline" label ("Other", "not a standard view", "declined", "unsure")
  wrong anatomy  any other ai_output (the silent error)

Output: per machine and overall, counts and rates per 100 scans with 95% Wilson intervals, and a verdict against the
thresholds the hospital fixed BEFORE the pilot (--min-correct: lower bound of correct must reach it; --max-wrong:
upper bound of wrong anatomy must stay below it). The same summary split by calipers_on_frame if that column is filled.
This is a decision aid for the hospital's own committee, not a regulatory or clinical approval.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.stats import wilson  # noqa: E402

DECLINE = {"other", "not a standard view", "declined", "decline", "unsure", "none"}
REQUIRED = ("scan_id", "machine", "true_view", "ai_output")


def classify(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"scoring sheet is missing columns: {missing}")
    d = df.dropna(subset=list(REQUIRED)).copy()
    t = d["true_view"].astype(str).str.strip().str.lower()
    a = d["ai_output"].astype(str).str.strip().str.lower()
    d["outcome"] = "wrong anatomy"
    d.loc[a.isin(DECLINE), "outcome"] = "declined"
    d.loc[a == t, "outcome"] = "correct"
    return d


def rates(d: pd.DataFrame) -> dict:
    n = len(d)
    out = {"n": n}
    for o in ("correct", "declined", "wrong anatomy"):
        k = int((d["outcome"] == o).sum())
        lo, hi = wilson(k, n)
        out[o] = (k, 100 * k / n if n else float("nan"), 100 * lo, 100 * hi)
    return out


def verdict(r: dict, min_correct: float | None, max_wrong: float | None) -> str:
    notes = []
    if min_correct is not None:
        notes.append("correct OK" if r["correct"][2] >= min_correct else "correct BELOW threshold")
    if max_wrong is not None:
        notes.append("wrong anatomy OK" if r["wrong anatomy"][3] < max_wrong else "wrong anatomy NOT shown below threshold")
    return "; ".join(notes) or "–"


def table(groups: dict[str, pd.DataFrame], min_correct: float | None, max_wrong: float | None) -> str:
    L = ["| group | scans | correct per 100 [95% CI] | declined per 100 | wrong anatomy per 100 | verdict |",
         "|---|---|---|---|---|---|"]
    for name, g in groups.items():
        r = rates(g)
        cell = lambda o: f"{r[o][1]:.0f} [{r[o][2]:.0f}, {r[o][3]:.0f}] ({r[o][0]})"  # noqa: E731
        L.append(f"| {name} | {r['n']} | {cell('correct')} | {cell('declined')} | {cell('wrong anatomy')} | "
                 f"{verdict(r, min_correct, max_wrong)} |")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", required=True, type=Path)
    ap.add_argument("--min-correct", type=float, help="pre-set: lower 95%% bound of correct per 100 must reach this")
    ap.add_argument("--max-wrong", type=float, help="pre-set: upper 95%% bound of wrong anatomy per 100 must be below this")
    a = ap.parse_args()
    d = classify(pd.read_csv(a.sheet))
    groups = {"all machines": d, **{f"machine: {m}": g for m, g in d.groupby("machine")}}
    print("# Silent pilot summary\n")
    print(table(groups, a.min_correct, a.max_wrong))
    if "calipers_on_frame" in d.columns and d["calipers_on_frame"].notna().any():
        cal = {f"calipers on frame: {v}": g for v, g in d.groupby(d["calipers_on_frame"].astype(str).str.lower())}
        print("\n## By calipers on the saved frame\n")
        print(table(cal, None, None))
    print("\nWilson 95% intervals. One scan per patient per view keeps scans independent. "
          "Thresholds must be fixed before the pilot.")


if __name__ == "__main__":
    main()
