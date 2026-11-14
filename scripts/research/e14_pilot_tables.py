"""
scripts/research/e14_pilot_tables.py  (R8 O3: sample-size tables for a hospital's silent pilot)

Pure statistics (src/eval/samplesize.py, 95% Wilson intervals); no data. Writes results/json/E14_pilot.json and
results/tables/E14_pilot.md for the manuscript's pilot box.

  precision   scans per machine (and per view, if views are judged separately) so the 95% interval around an
              expected correct rate has half-width <= 5 or 3 points
  threshold   scans needed so that, if the tool is truly p accurate, its lower 95% bound clears a pre-set threshold
  zero        if the AI makes no silent (wrong-anatomy) error, scans needed to bound that rate below 5%, 2%, 1%;
              and the bound achieved with 50, 100, 200 scans
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from src.eval import samplesize as S  # noqa: E402

OUT_JSON = Path("results/json/E14_pilot.json")
OUT_MD = Path("results/tables/E14_pilot.md")
EXPECTED = (0.80, 0.85, 0.90, 0.95)
HALF = (0.05, 0.03)
THRESHOLD_PAIRS = ((0.95, 0.90), (0.90, 0.85), (0.90, 0.80), (0.85, 0.75))
ZERO_UPPER = (0.05, 0.02, 0.01)
ZERO_N = (50, 100, 200)


def tables() -> dict:
    return {
        "status": "statistics only (R8 O3); 95% Wilson intervals; one scan per patient per view",
        "precision": {f"{int(100 * p)}": {f"pm{int(100 * h)}": S.n_for_halfwidth(p, h) for h in HALF} for p in EXPECTED},
        "threshold": {f"{int(100 * p)}_over_{int(100 * t)}": S.n_to_show_above(p, t) for p, t in THRESHOLD_PAIRS},
        "zero_events_n": {f"below_{int(100 * u)}": S.n_zero_events_for_upper(u) for u in ZERO_UPPER},
        "zero_events_upper": {str(n): round(100 * S.zero_event_upper(n), 1) for n in ZERO_N},
    }


def markdown(t: dict) -> str:
    L = ["# E14: scans needed for a local silent pilot (95% Wilson intervals)", "",
         "| expected correct per 100 | scans for ±5 | scans for ±3 |", "|---|---|---|"]
    for p, r in t["precision"].items():
        L.append(f"| {p} | {r['pm5']} | {r['pm3']} |")
    L += ["", "| if the tool is truly … per 100 correct | to show it is above … | scans needed |", "|---|---|---|"]
    for k, n in t["threshold"].items():
        p, thr = k.split("_over_")
        L.append(f"| {p} | {thr} | {n} |")
    L += ["", "| no silent error seen; to show the rate is below … per 100 | scans needed |", "|---|---|"]
    for k, n in t["zero_events_n"].items():
        L.append(f"| {k.split('_')[1]} | {n} |")
    L += ["", "| scans with no silent error | upper 95% bound per 100 |", "|---|---|"]
    for n, u in t["zero_events_upper"].items():
        L.append(f"| {n} | {u} |")
    L.append("")
    return "\n".join(L)


def main() -> None:
    t = tables()
    OUT_JSON.write_text(json.dumps(t, indent=1), encoding="utf-8")
    OUT_MD.write_text(markdown(t), encoding="utf-8")
    print(markdown(t))


if __name__ == "__main__":
    main()
