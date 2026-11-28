"""Tie-robust average precision over the stored scores.

WHY THIS EXISTS. The stored scores are float32 softmax probabilities widened
to float64, and they saturate: many proposals share one score, often exactly
1.0. src/metrics.py:average_precision ranks with a stable argsort, so inside
a tie the order is the order of the score file, which is an accident of
decode order and carries no information. This module gives the
order-free alternative and the two bounds.

GROUPED AP treats each distinct score as ONE threshold: one precision-recall
point per distinct score, taken after every proposal at that score is
admitted. It is what any threshold on the score can actually realise, and it
does not depend on the order inside a tie.

TIE-ORDERED AP reuses the committed function unchanged and only presorts the
input by (-score, label), so the stable sort inside the metric keeps
positives first or negatives first inside every tie. Over all tie orders
these are the largest and smallest AP the committed function can return,
since each positive then sits at its earliest or latest possible rank.

GROUPED AP IS NOT A TIE ORDER and is not bounded by those two. A tie made up
only of positives credits every member at the group-end precision, which is
above what any per-item order credits the earlier members, so grouped AP can
exceed the positives-first bound. tests/test_tie_ap.py pins this.

src/metrics.py is NOT modified. The committed numbers stay what they are.
"""

from __future__ import annotations

import numpy as np

from src import metrics


def _scored(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    if scores.shape != labels.shape:
        raise ValueError("scores and labels differ in length")
    keep = labels != metrics.IGNORED
    return scores[keep], labels[keep]


def grouped_pr(scores, labels, n_gt_boxes):
    """Precision and recall at each distinct score, highest first.

    Returns (thresholds, tp, fp, precision, recall), one entry per distinct
    score among non-ignored proposals.
    """
    if n_gt_boxes <= 0:
        raise ValueError("n_gt_boxes must be positive; it is the denominator")
    s, lab = _scored(scores, labels)
    if s.size == 0:
        e = np.empty(0)
        return e, e, e, e, e
    order = np.argsort(-s, kind="stable")
    s = s[order]
    hit = (lab[order] == metrics.POSITIVE).astype(np.float64)
    tp = np.cumsum(hit)
    fp = np.cumsum(1.0 - hit)
    last = np.r_[s[1:] != s[:-1], True]      # final index of each tie group
    tp, fp, thr = tp[last], fp[last], s[last]
    precision = tp / np.maximum(tp + fp, 1e-12)
    recall = tp / float(n_gt_boxes)
    return thr, tp, fp, precision, recall


def grouped_average_precision(scores, labels, n_gt_boxes):
    """All-point AP with one precision-recall point per distinct score.

    Same interpolation as src/metrics.py: the sum over recall increments of
    the precision at that point. On a tie-free input the two are identical.
    """
    _, _, _, precision, recall = grouped_pr(scores, labels, n_gt_boxes)
    if recall.size == 0:
        return 0.0
    dr = np.diff(np.r_[0.0, recall])
    return float(np.sum(precision * dr))


def tie_ordered(scores, labels, positives_first):
    """Presort so that every tie holds positives first, or negatives first.

    A stable argsort on -score downstream then keeps that order.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    key = (labels != metrics.POSITIVE) if positives_first \
        else (labels == metrics.POSITIVE)
    order = np.lexsort((key, -scores))
    return scores[order], labels[order]


def tie_ordered_average_precision(scores, labels, n_gt_boxes,
                                  positives_first):
    s, lab = tie_ordered(scores, labels, positives_first)
    return metrics.average_precision(s, lab, n_gt_boxes)[0]


def grouped_max_f1(scores, labels, n_gt_boxes):
    """Maximum F1 over distinct-score thresholds, the order-free counterpart
    of tools/evaluate_final.py:max_f1_threshold."""
    thr, tp, fp, precision, recall = grouped_pr(scores, labels, n_gt_boxes)
    if thr.size == 0:
        return {"threshold": float("nan"), "f1": 0.0,
                "precision": 0.0, "recall": 0.0}
    f1 = np.where(precision + recall > 0,
                  2 * precision * recall / np.maximum(precision + recall,
                                                      1e-12), 0.0)
    i = int(np.argmax(f1))
    return {"threshold": float(thr[i]), "f1": float(f1[i]),
            "precision": float(precision[i]), "recall": float(recall[i]),
            "tp": int(tp[i]), "fp": int(fp[i])}
