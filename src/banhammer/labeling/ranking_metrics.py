"""Ranking quality of a score against accept or reject labels, and what a threshold costs.

Functional module: metric formulas, stateless transformations of two arrays.
"""

import numpy as np
from numpy.typing import NDArray


def roc_auc(scores: NDArray[np.float64], positives: NDArray[np.bool_]) -> float | None:
    """The chance that a random positive scores above a random negative, ties counting half.

    None when there is no positive or no negative, because the chance is then undefined.
    """
    above = scores[positives][:, np.newaxis]
    below = scores[~positives][np.newaxis, :]
    if above.size == 0 or below.size == 0:
        return None
    wins = (above > below).sum() + 0.5 * (above == below).sum()
    return float(wins / (above.size * below.size))


def average_precision(scores: NDArray[np.float64], positives: NDArray[np.bool_]) -> float | None:
    """The area under the precision-recall curve, a step per distinct score; None with no positive.

    Items that share a score are taken together, so a tie never helps the metric by order.
    """
    if not positives.any():
        return None
    order = np.argsort(-scores, kind="stable")
    ranked_scores = scores[order]
    found = np.cumsum(positives[order])
    group_ends = np.flatnonzero(np.append(ranked_scores[1:] != ranked_scores[:-1], True))
    precision = found[group_ends] / (group_ends + 1)
    recall = found[group_ends] / positives.sum()
    return float(np.sum(np.diff(recall, prepend=0.0) * precision))


def recall_at_or_above(
    scores: NDArray[np.float64], positives: NDArray[np.bool_], threshold: float
) -> float | None:
    """The share of the positives that score at least `threshold`; None with no positive."""
    if not positives.any():
        return None
    return float((scores[positives] >= threshold).sum() / positives.sum())


def share_below(scores: NDArray[np.float64], threshold: float) -> float | None:
    """The share of the scores under `threshold`; None with no score."""
    if scores.size == 0:
        return None
    return float((scores < threshold).mean())
