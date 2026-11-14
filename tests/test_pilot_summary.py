"""R8 O3: silent-pilot summary classifies outcomes and computes per-100 rates with Wilson intervals."""
from __future__ import annotations

import subprocess
import sys

import pandas as pd
import pytest

sys.path.insert(0, "scripts")
import pilot_summary as PS  # noqa: E402


def sheet() -> pd.DataFrame:
    # 10 scans: 7 correct, 2 declined ('Other', 'not a standard view'), 1 wrong anatomy
    return pd.DataFrame({
        "scan_id": [f"s{i}" for i in range(10)],
        "machine": ["A"] * 6 + ["B"] * 4,
        "true_view": ["Head", "Head", "Abdomen", "Femur", "Head", "Thorax", "Head", "Abdomen", "Femur", "Head"],
        "ai_output": ["head", "Head", "Abdomen", "Femur", "Other", "Thorax", "Head", "not a standard view", "Head", "Head"],
    })


def test_classify_hand_counted():
    d = PS.classify(sheet())
    assert d["outcome"].value_counts().to_dict() == {"correct": 7, "declined": 2, "wrong anatomy": 1}
    r = PS.rates(d)
    assert r["correct"][1] == pytest.approx(70.0)
    # Wilson 95% for 7/10: (0.3968, 0.8922)
    assert r["correct"][2] == pytest.approx(39.68, abs=0.01)
    assert r["correct"][3] == pytest.approx(89.22, abs=0.01)


def test_verdict_uses_bounds():
    r = PS.rates(PS.classify(sheet()))
    assert "BELOW" in PS.verdict(r, min_correct=50, max_wrong=None)     # lower bound 39.7 < 50
    assert "NOT shown" in PS.verdict(r, None, max_wrong=20)             # upper bound of 1/10 is 40.4


def test_missing_columns():
    with pytest.raises(SystemExit):
        PS.classify(pd.DataFrame({"scan_id": [1]}))


def test_cli_on_template():
    rc = subprocess.run([sys.executable, "scripts/pilot_summary.py", "--sheet",
                         "docs/research/pilot/silent_pilot_scoring_sheet.csv", "--min-correct", "80"],
                        capture_output=True, text=True)
    assert rc.returncode == 0, rc.stderr
    assert "all machines" in rc.stdout and "calipers on frame" in rc.stdout
