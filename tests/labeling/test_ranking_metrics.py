import numpy as np
import pytest

from banhammer.labeling.ranking_metrics import (
    average_precision,
    recall_at_or_above,
    roc_auc,
    share_below,
)


def arrays(scores: list[float], labels: list[bool]) -> tuple[np.ndarray, np.ndarray]:
    return np.array(scores, dtype=np.float64), np.array(labels, dtype=np.bool_)


def test_a_perfect_ranking_has_auc_and_average_precision_one() -> None:
    scores, labels = arrays([0.9, 0.8, 0.2, 0.1], [True, True, False, False])
    assert roc_auc(scores, labels) == 1.0
    assert average_precision(scores, labels) == 1.0


def test_a_reversed_ranking_has_auc_zero() -> None:
    scores, labels = arrays([0.1, 0.2, 0.8, 0.9], [True, True, False, False])
    assert roc_auc(scores, labels) == 0.0


def test_ties_count_half_in_the_auc() -> None:
    scores, labels = arrays([0.5, 0.5, 0.5, 0.5], [True, False, True, False])
    assert roc_auc(scores, labels) == 0.5


def test_the_average_precision_of_a_known_ranking() -> None:
    scores, labels = arrays([0.9, 0.8, 0.7, 0.6], [True, False, True, False])
    assert average_precision(scores, labels) == pytest.approx((1 / 1 + 2 / 3) / 2)


def test_the_average_precision_takes_tied_scores_together() -> None:
    scores, labels = arrays([0.5, 0.5, 0.1], [True, False, False])
    assert average_precision(scores, labels) == pytest.approx(0.5)
    reordered = arrays([0.5, 0.5, 0.1], [False, True, False])
    assert average_precision(*reordered) == pytest.approx(0.5)


def test_one_class_only_leaves_the_ranking_undefined() -> None:
    only_accepted = arrays([0.9, 0.1], [True, True])
    only_rejected = arrays([0.9, 0.1], [False, False])
    assert roc_auc(*only_accepted) is None
    assert roc_auc(*only_rejected) is None
    assert average_precision(*only_rejected) is None
    assert average_precision(*only_accepted) == 1.0


def test_recall_at_a_threshold_counts_the_accepted_pairs_at_or_above_it() -> None:
    scores, labels = arrays([0.9, 0.3, 0.05, 0.4], [True, True, True, False])
    assert recall_at_or_above(scores, labels, 0.3) == pytest.approx(2 / 3)
    assert recall_at_or_above(scores, labels, 0.01) == 1.0
    assert recall_at_or_above(scores, labels, 0.95) == 0.0
    assert recall_at_or_above(*arrays([0.5], [False]), 0.1) is None


def test_the_share_below_a_threshold_excludes_the_threshold_itself() -> None:
    scores = np.array([0.1, 0.2, 0.3, 0.4])
    assert share_below(scores, 0.3) == 0.5
    assert share_below(scores, 0.1) == 0.0
    assert share_below(np.array([]), 0.5) is None
