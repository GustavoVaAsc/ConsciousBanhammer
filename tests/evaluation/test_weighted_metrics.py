import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from banhammer.evaluation import Weighting
from banhammer.evaluation.metrics import (
    accuracy,
    calibration_bins,
    confusion_matrix,
    expected_calibration_error,
    f1_per_class,
    macro_f1,
    merge_classes,
    multiclass_brier,
    precision_recall,
    rate,
    weighted_kappa,
)

TRUE = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3, 3])
PRED = np.array([0, 0, 1, 1, 2, 2, 3, 3, 3, 2])
ONES = np.ones(TRUE.size)
labelled = st.lists(
    st.tuples(st.integers(0, 3), st.integers(0, 3), st.integers(1, 4)), min_size=1, max_size=40
)


def unpack(items: list[tuple[int, int, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.array([t for t, _, _ in items]),
        np.array([p for _, p, _ in items]),
        np.array([float(w) for _, _, w in items]),
    )


def test_a_weighted_rate_is_the_weighted_share() -> None:
    hits = np.array([True, False, True])
    assert rate(hits, np.array([1.0, 1.0, 2.0])) == pytest.approx(0.75)


def test_a_rate_whose_weights_sum_to_zero_is_undefined() -> None:
    assert np.isnan(rate(np.array([True]), np.array([0.0])))


def test_a_rate_of_ones_is_the_plain_rate() -> None:
    hits = TRUE == PRED
    assert rate(hits, ONES) == rate(hits)


def test_the_weighted_confusion_matrix_sums_the_weights_of_each_cell() -> None:
    weights = np.arange(1.0, TRUE.size + 1)
    cells = confusion_matrix(TRUE, PRED, 4, weights)
    assert cells[0, 0] == pytest.approx(1 + 2)
    assert cells[0, 1] == pytest.approx(3)
    assert cells[3, 2] == pytest.approx(10)
    assert cells.sum() == pytest.approx(weights.sum())


def test_ones_give_the_unweighted_confusion_matrix() -> None:
    assert (
        confusion_matrix(TRUE, PRED, 4, ONES).tolist() == confusion_matrix(TRUE, PRED, 4).tolist()
    )


def test_accuracy_takes_weights() -> None:
    weights = np.array([1.0] * 5 + [3.0] * 5)
    hits = (TRUE == PRED).astype(float)
    assert accuracy(TRUE, PRED, weights) == pytest.approx((hits * weights).sum() / weights.sum())


def test_merging_the_two_highest_classes_sums_their_rows_and_columns() -> None:
    cells = confusion_matrix(TRUE, PRED, 4)
    merged = merge_classes(cells, ((0,), (1,), (2, 3)))
    assert merged.tolist() == [[2, 1, 0], [0, 1, 1], [0, 0, 5]]


def test_f1_per_class_by_hand() -> None:
    f1 = f1_per_class(confusion_matrix(TRUE, PRED, 4))
    assert f1 == pytest.approx([0.8, 0.5, 0.4, 2 / 3])


def test_f1_of_a_class_that_never_occurs_is_undefined() -> None:
    f1 = f1_per_class(confusion_matrix(np.array([0, 0]), np.array([0, 0]), 3))
    assert f1[0] == pytest.approx(1.0)
    assert np.isnan(f1[1:]).all()


def test_the_macro_f1_is_the_mean_of_the_defined_f1() -> None:
    cells = confusion_matrix(TRUE, PRED, 4)
    assert macro_f1(cells) == pytest.approx(np.nanmean(f1_per_class(cells)))


def test_the_calibration_bins_hold_weight_confidence_and_correct_weight_per_bin() -> None:
    confidence = np.array([0.05, 0.15, 0.95, 1.0, 0.0])
    correct = np.array([True, False, True, True, False])
    weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    bins = calibration_bins(confidence, correct, 10, weights)
    assert bins.weight.tolist() == pytest.approx([6.0, 2.0, 0, 0, 0, 0, 0, 0, 0, 7.0])
    assert bins.confidence_sum[9] == pytest.approx(0.95 * 3 + 4.0)
    assert bins.correct_sum.tolist() == pytest.approx([1.0, 0, 0, 0, 0, 0, 0, 0, 0, 7.0])
    assert bins.count.tolist() == [2, 1, 0, 0, 0, 0, 0, 0, 0, 2]


def test_the_weighted_ece_by_hand() -> None:
    confidence = np.array([0.9, 0.9, 0.5])
    correct = np.array([True, False, True])
    weights = np.array([1.0, 3.0, 4.0])
    expected = (abs(1.0 - 0.9 * 4.0) + abs(4.0 - 0.5 * 4.0)) / 8.0
    assert expected_calibration_error(confidence, correct, 10, weights) == pytest.approx(expected)


def test_the_weighted_brier_score_by_hand() -> None:
    probabilities = np.array([[1.0, 0.0], [0.5, 0.5]])
    true = np.array([0, 1])
    weights = np.array([1.0, 3.0])
    assert multiclass_brier(probabilities, true, weights) == pytest.approx(3 * 0.5 / 4)


def test_ones_give_the_unweighted_calibration_metrics() -> None:
    rng = np.random.default_rng(0)
    confidence = rng.uniform(0.25, 1.0, 50)
    correct = rng.uniform(size=50) < confidence
    ones = np.ones(50)
    assert expected_calibration_error(confidence, correct, 10, ones) == pytest.approx(
        expected_calibration_error(confidence, correct, 10)
    )


@given(labelled)
def test_an_integer_weight_is_a_repeated_pair(items: list[tuple[int, int, int]]) -> None:
    true, pred, weights = unpack(items)
    repeats = weights.astype(int)
    repeated_true, repeated_pred = np.repeat(true, repeats), np.repeat(pred, repeats)
    weighted = confusion_matrix(true, pred, 4, weights)
    assert weighted.tolist() == confusion_matrix(repeated_true, repeated_pred, 4).tolist()
    assert accuracy(true, pred, weights) == pytest.approx(accuracy(repeated_true, repeated_pred))
    for weighting in Weighting:
        kappa = weighted_kappa(weighted, weighting)
        expected = weighted_kappa(confusion_matrix(repeated_true, repeated_pred, 4), weighting)
        assert kappa == pytest.approx(expected, nan_ok=True)


@given(labelled, st.floats(0.01, 100.0))
def test_scaling_every_weight_changes_no_metric(
    items: list[tuple[int, int, int]], factor: float
) -> None:
    true, pred, weights = unpack(items)
    cells = confusion_matrix(true, pred, 4, weights)
    scaled = confusion_matrix(true, pred, 4, weights * factor)
    assert macro_f1(scaled) == pytest.approx(macro_f1(cells), nan_ok=True)
    assert weighted_kappa(scaled, Weighting.QUADRATIC) == pytest.approx(
        weighted_kappa(cells, Weighting.QUADRATIC), nan_ok=True
    )
    for left, right in zip(precision_recall(scaled), precision_recall(cells), strict=True):
        assert left == pytest.approx(right, nan_ok=True)
