"""
scripts/research/e15_own_hospital_standard_views.py  (JAPI final revision, POST-HOC, exploratory)

The external sets contain standard views only, while the FPDB test set also contains non-standard images ("Other").
E13's own-hospital figure covers the whole FPDB test set, so it is not like for like with the external figure. This
script repeats E13 for the legacy convnext_tiny model on the FPDB test images that are standard views, and on those
showing a body part present in the external sets. Existing predictions only; same definitions, bootstrap and seed as E13.

Outputs: results/json/E15_own_hospital.json, results/tables/E15_own_hospital.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "scripts/research")
from e13_per100 import LEGACY, OUTCOMES, load, per100  # noqa: E402
from src.eval.scoring import estimate_json  # noqa: E402
from src.eval.stats import RatioMetric, cluster_bootstrap  # noqa: E402

EXTERNAL_PARTS = ("Head", "Abdomen", "Femur", "Thorax")


def main() -> None:
    d = load(LEGACY, "fpdb_test")
    part = d["true_collapsed"].astype(str)
    sets = {"all_images": d, "standard_views": d[part != "Other"], "external_body_parts": d[part.isin(EXTERNAL_PARTS)]}
    res = {"status": "post-hoc, exploratory", "unit": "per 100 scans", "model": LEGACY,
           "sets": {k: {o: per100(estimate_json(cluster_bootstrap(x.reset_index(drop=True), RatioMetric(o, o))))
                        for o in OUTCOMES} for k, x in sets.items()}}
    Path("results/json/E15_own_hospital.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    rows = ["# E15: own-hospital results on standard views only (post-hoc, exploratory)", "",
            f"Model {LEGACY}, FPDB test set, per 100 scans, 95% patient-cluster CIs. The external sets contain standard "
            "views only, so 'standard views' is the like-for-like comparison.", "",
            "| set | images | correct | declined | wrong anatomy |", "|---|---|---|---|---|"]
    for k, r in res["sets"].items():
        cells = " | ".join(f"{r[o]['point']:.1f} [{r[o]['lo']:.1f}, {r[o]['hi']:.1f}]" for o in OUTCOMES)
        rows.append(f"| {k.replace('_', ' ')} | {len(sets[k]):,} | {cells} |")
    Path("results/tables/E15_own_hospital.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows[4:]))


if __name__ == "__main__":
    main()
