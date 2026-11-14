"""R8 O3 sample-size helpers, checked against hand-computed Wilson closed forms."""
from __future__ import annotations

import pytest

from src.eval import samplesize as S
from src.eval.stats import wilson


def test_zero_event_upper_closed_form():
    # 0 events in 100: z^2 / (100 + z^2) = 3.8415 / 103.8415 = 0.03699
    assert S.zero_event_upper(100) == pytest.approx(3.841459 / 103.841459, rel=1e-6)
    assert S.zero_event_upper(100) == pytest.approx(wilson(0, 100)[1], rel=1e-6)


def test_n_zero_events_for_upper():
    # need z^2 (1 - 0.05) / 0.05 = 72.99 < n  ->  n = 73
    assert S.n_zero_events_for_upper(0.05) == 73
    assert S.zero_event_upper(73) < 0.05 <= S.zero_event_upper(72)
    # 1% bound: 3.8415 * 0.99 / 0.01 = 380.3 -> 381
    assert S.n_zero_events_for_upper(0.01) == 381


def test_n_to_show_above_all_correct():
    # all n correct: lower bound n / (n + z^2) > 0.9  <=>  n > 9 z^2 = 34.57  ->  n = 35
    assert S.n_to_show_above(1.0, 0.9) == 35


def test_n_for_halfwidth_is_minimal():
    n = S.n_for_halfwidth(0.9, 0.05)
    k = round(0.9 * n)
    lo, hi = wilson(k, n)
    assert (hi - lo) / 2 <= 0.05
    k1 = round(0.9 * (n - 1))
    lo1, hi1 = wilson(k1, n - 1)
    assert (hi1 - lo1) / 2 > 0.05
    # normal approximation 1.96^2 * 0.09 / 0.0025 = 138.3; Wilson needs a similar number
    assert 120 <= n <= 160


def test_threshold_must_be_below_expected():
    with pytest.raises(ValueError):
        S.n_to_show_above(0.8, 0.9)
