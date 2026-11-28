"""Unit tests for src/tie_ap.py. Seeds are set explicitly.

Run with: python -m pytest tests/test_tie_ap.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import metrics  # noqa: E402
from src import tie_ap  # noqa: E402

P, N, I = metrics.POSITIVE, metrics.NEGATIVE, metrics.IGNORED


def _tie_free(seed, n=20000):
    rng = np.random.default_rng(seed)
    scores = rng.permutation(n).astype(np.float64) / n   # distinct by design
    labels = rng.choice([P, N, I], size=n, p=[0.05, 0.93, 0.02])
    n_gt = int((labels == P).sum()) + 37                 # unproposed boxes
    return scores, labels, n_gt


def test_grouped_equals_committed_on_tie_free_input():
    for seed in (1, 2, 3):
        s, lab, n_gt = _tie_free(seed)
        assert np.unique(s).size == s.size
        committed = metrics.average_precision(s, lab, n_gt)[0]
        grouped = tie_ap.grouped_average_precision(s, lab, n_gt)
        assert abs(committed - grouped) <= 1e-12, (seed, committed, grouped)


def test_tie_orders_equal_committed_on_tie_free_input():
    s, lab, n_gt = _tie_free(4)
    committed = metrics.average_precision(s, lab, n_gt)[0]
    for pf in (True, False):
        assert tie_ap.tie_ordered_average_precision(s, lab, n_gt, pf) == \
            committed


def test_hand_worked_tie():
    # 0.9 holds one positive and one negative; 0.5 holds one positive.
    s = np.array([0.9, 0.9, 0.5])
    lab = np.array([P, N, P])
    # grouped: (p 1/2, r 1/2), then (p 2/3, r 1)  -> 1/4 + 1/3
    assert abs(tie_ap.grouped_average_precision(s, lab, 2)
               - (0.25 + 1 / 3)) <= 1e-15
    # positives first: (1, 1/2), then (2/3, 1)    -> 1/2 + 1/3
    assert abs(tie_ap.tie_ordered_average_precision(s, lab, 2, True)
               - (0.5 + 1 / 3)) <= 1e-15
    # negatives first: (1/2, 1/2), then (2/3, 1)  -> 1/4 + 1/3
    assert abs(tie_ap.tie_ordered_average_precision(s, lab, 2, False)
               - (0.25 + 1 / 3)) <= 1e-15


def test_grouped_ignores_tie_order_and_committed_lies_within_bounds():
    rng = np.random.default_rng(5)
    s = np.round(rng.random(5000), 2)                    # heavy ties
    lab = rng.choice([P, N, I], size=s.size, p=[0.2, 0.78, 0.02])
    n_gt = int((lab == P).sum()) + 11
    g = tie_ap.grouped_average_precision(s, lab, n_gt)
    perm = rng.permutation(s.size)
    assert abs(tie_ap.grouped_average_precision(s[perm], lab[perm], n_gt)
               - g) <= 1e-12
    hi = tie_ap.tie_ordered_average_precision(s, lab, n_gt, True)
    lo = tie_ap.tie_ordered_average_precision(s, lab, n_gt, False)
    c = metrics.average_precision(s[perm], lab[perm], n_gt)[0]
    assert lo - 1e-12 <= c <= hi + 1e-12


def test_grouped_is_not_a_tie_order():
    # Two positives tied after one negative. Every order of the committed
    # function credits the first positive at precision 1/2; grouped credits
    # both at the group-end precision 2/3, above the positives-first bound.
    s = np.array([0.9, 0.5, 0.5])
    lab = np.array([N, P, P])
    hi = tie_ap.tie_ordered_average_precision(s, lab, 2, True)
    assert abs(hi - (0.5 * 0.5 + (2 / 3) * 0.5)) <= 1e-15
    assert abs(tie_ap.grouped_average_precision(s, lab, 2)
               - (2 / 3)) <= 1e-15


def test_ignored_are_dropped():
    s = np.array([0.9, 0.8, 0.7])
    assert tie_ap.grouped_average_precision(
        s, np.array([P, I, N]), 1) == \
        tie_ap.grouped_average_precision(s[[0, 2]], np.array([P, N]), 1)
