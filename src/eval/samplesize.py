"""
src/eval/samplesize.py  (R8 O3: how many scans a hospital needs for a local "silent pilot")

All intervals are 95% Wilson score intervals (``src.eval.stats.wilson``), which behave well for rates near 0 or 1
(silent errors, declines). Counts are per machine and, where stated, per view. One scan per patient per view keeps
the scans independent; with several scans per patient, the numbers below are a minimum.

  n_for_halfwidth(p, h)        scans needed so the interval around an expected rate p has half-width <= h
  n_to_show_above(p, t)        scans needed so that, if the tool is truly p accurate, the lower bound clears t
  zero_event_upper(n)          if the AI makes 0 errors of a kind in n scans, the upper bound on that error rate
  n_zero_events_for_upper(u)   scans with 0 errors needed to bound that error rate below u
"""
from __future__ import annotations

import math

from src.eval.stats import wilson

Z = 1.959963984540054          # two-sided 95%


def n_for_halfwidth(p: float, h: float, n_max: int = 100_000) -> int:
    """Smallest n whose Wilson interval at k = round(p n) has half its width, (hi - lo) / 2, at most h."""
    for n in range(1, n_max + 1):
        k = round(p * n)
        lo, hi = wilson(k, n)
        if (hi - lo) / 2 <= h:
            return n
    raise ValueError("n_max reached")


def n_to_show_above(p: float, threshold: float, n_max: int = 100_000) -> int:
    """Smallest n whose Wilson lower bound at k = floor(p n) (conservative) exceeds ``threshold``."""
    if p <= threshold:
        raise ValueError("expected rate must exceed the threshold")
    for n in range(1, n_max + 1):
        if wilson(math.floor(p * n + 1e-9), n)[0] > threshold:
            return n
    raise ValueError("n_max reached")


def zero_event_upper(n: int) -> float:
    """Wilson upper bound with 0 events in n: z^2 / (n + z^2)."""
    return Z ** 2 / (n + Z ** 2)


def n_zero_events_for_upper(u: float) -> int:
    """Smallest n with zero_event_upper(n) < u, i.e. n > z^2 (1 - u) / u."""
    return math.floor(Z ** 2 * (1 - u) / u) + 1
