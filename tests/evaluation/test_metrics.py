import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from sklearn.metrics import (
    brier_score_loss,
    cohen_kappa_score,
    f1_score,
    precision_recall_fscore_support,
)

from banhammer.evaluation import Weighting
from banhammer.evaluation.metrics import (
    accuracy,
    confusion_matrix,
    expected_calibration_error,
    macro_f1,
    multiclass_brier,
    precision_recall,
    rate,
    weighted_kappa,
)

TRUE = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3, 3])
PRED = np.array([0, 0, 1, 1, 2, 2, 3, 3, 3, 2])
CLASSES = [0, 1, 2, 3]
labels = st.lists(st.tuples(st.integers(0, 3), st.integers(0, 3)), min_size=1, max_size=60)


def confusion() -> np.ndarray:
    return confusion_matrix(TRUE, PRED, 4)


def split(pairs: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    return np.array([t for t, _ in pairs]), np.array([p for _, p in pairs])


def test_rate_of_an_empty_array_is_undefined() -> None:
    assert np.isnan(rate(np.array([], dtype=bool)))


def test_accuracy_counts_exact_matches() -> None:
    assert accuracy(TRUE, PRED) == pytest.approx(0.6)


def test_confusion_matrix_has_true_classes_on_the_rows() -> None:
    expected = [[2, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [0, 0, 1, 2]]
    assert confusion().tolist() == expected


def test_precision_and_recall_by_hand() -> None:
    precision, recall = precision_recall(confusion())
    assert precision == pytest.approx([1.0, 0.5, 1 / 3, 2 / 3])
    assert recall == pytest.approx([2 / 3, 0.5, 0.5, 2 / 3])


def test_a_class_never_predicted_has_no_precision_and_a_class_never_true_has_no_recall() -> None:
    precision, recall = precision_recall(
        confusion_matrix(np.array([0, 0, 1]), np.array([0, 0, 0]), 3)
    )
    assert np.isnan(precision[1])
    assert np.isnan(recall[2])
    assert precision[0] == pytest.approx(2 / 3)


def test_macro_f1_by_hand() -> None:
    assert macro_f1(confusion()) == pytest.approx((0.8 + 0.5 + 0.4 + 2 / 3) / 4)


def test_macro_f1_skips_a_class_that_is_neither_true_nor_predicted() -> None:
    two_class = confusion_matrix(np.array([0, 1, 1]), np.array([0, 1, 0]), 4)
    assert macro_f1(two_class) == pytest.approx((2 / 3 + 2 / 3) / 2)


def test_quadratic_weighted_kappa_by_hand() -> None:
    assert weighted_kappa(confusion(), Weighting.QUADRATIC) == pytest.approx(23 / 27)


def test_cohen_kappa_by_hand() -> None:
    assert weighted_kappa(confusion(), Weighting.NONE) == pytest.approx(1 - 4 / 7.5)


def test_kappa_of_perfect_agreement_is_one_and_of_one_constant_label_is_undefined() -> None:
    perfect = confusion_matrix(np.array([0, 1, 2, 3]), np.array([0, 1, 2, 3]), 4)
    assert weighted_kappa(perfect, Weighting.QUADRATIC) == pytest.approx(1.0)
    constant = confusion_matrix(np.array([1, 1]), np.array([1, 1]), 4)
    assert np.isnan(weighted_kappa(constant, Weighting.QUADRATIC))
    assert np.isnan(
        weighted_kappa(
            confusion_matrix(np.array([], dtype=int), np.array([], dtype=int), 4), Weighting.NONE
        )
    )


def test_ece_by_hand_with_two_bins() -> None:
    confidence = np.array([0.95, 0.85, 0.65, 0.55, 0.15])
    correct = np.array([True, True, False, True, False])
    assert expected_calibration_error(confidence, correct, 2) == pytest.approx(0.03)


def test_ece_by_hand_with_one_item_per_bin() -> None:
    confidence = np.array([0.95, 0.85, 0.65, 0.55, 0.15])
    correct = np.array([True, True, False, True, False])
    assert expected_calibration_error(confidence, correct, 10) == pytest.approx(0.29)


def test_ece_puts_an_edge_confidence_in_the_lower_bin_and_zero_in_the_first() -> None:
    confidence = np.array([0.5, 0.0, 1.0])
    correct = np.array([False, False, True])
    assert expected_calibration_error(confidence, correct, 2) == pytest.approx(0.5 / 3)


def test_ece_of_a_perfectly_calibrated_bin_is_zero() -> None:
    confidence = np.full(10, 0.7)
    correct = np.array([True] * 7 + [False] * 3)
    assert expected_calibration_error(confidence, correct, 10) == pytest.approx(0.0)


def test_ece_of_nothing_is_undefined() -> None:
    assert np.isnan(expected_calibration_error(np.array([]), np.array([], dtype=bool), 10))


def test_multiclass_brier_by_hand_and_against_the_binary_score() -> None:
    probabilities = np.array([[0.7, 0.3], [0.2, 0.8]])
    true = np.array([0, 1])
    assert multiclass_brier(probabilities, true) == pytest.approx(0.13)
    assert multiclass_brier(probabilities, true) == pytest.approx(
        2 * brier_score_loss(true, probabilities[:, 1])
    )


def test_a_confident_wrong_answer_has_the_worst_brier_score() -> None:
    assert multiclass_brier(np.array([[1.0, 0.0]]), np.array([1])) == pytest.approx(2.0)


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.UndefinedMetricWarning")
@given(labels)
def test_the_formulas_match_scikit_learn(pairs: list[tuple[int, int]]) -> None:
    true, pred = split(pairs)
    matrix = confusion_matrix(true, pred, 4)
    present = sorted(set(true) | set(pred))
    precision, recall = precision_recall(matrix)
    reference = precision_recall_fscore_support(true, pred, labels=CLASSES, zero_division=np.nan)
    np.testing.assert_allclose(precision, reference[0], equal_nan=True)
    np.testing.assert_allclose(recall, reference[1], equal_nan=True)
    assert macro_f1(matrix) == pytest.approx(f1_score(true, pred, labels=present, average="macro"))
    for weighting, name in ((Weighting.QUADRATIC, "quadratic"), (Weighting.NONE, None)):
        ours = weighted_kappa(matrix, weighting)
        theirs = cohen_kappa_score(true, pred, labels=CLASSES, weights=name)
        assert (np.isnan(ours) and np.isnan(theirs)) or ours == pytest.approx(theirs)


@given(labels)
def test_metrics_stay_inside_their_bounds(pairs: list[tuple[int, int]]) -> None:
    true, pred = split(pairs)
    matrix = confusion_matrix(true, pred, 4)
    assert 0.0 <= accuracy(true, pred) <= 1.0
    assert 0.0 <= macro_f1(matrix) <= 1.0
    kappa = weighted_kappa(matrix, Weighting.QUADRATIC)
    assert np.isnan(kappa) or -1.0 <= kappa <= 1.0 + 1e-12


@given(labels.flatmap(lambda pairs: st.tuples(st.just(pairs), st.permutations(range(len(pairs))))))
def test_metrics_do_not_depend_on_the_order_of_the_items(
    case: tuple[list[tuple[int, int]], list[int]],
) -> None:
    pairs, order = case
    true, pred = split(pairs)
    shuffled = confusion_matrix(true[order], pred[order], 4)
    assert confusion_matrix(true, pred, 4).tolist() == shuffled.tolist()


@given(st.lists(st.tuples(st.floats(0.0, 1.0), st.booleans()), min_size=1, max_size=60))
def test_ece_is_a_share(items: list[tuple[float, bool]]) -> None:
    confidence = np.array([c for c, _ in items])
    correct = np.array([k for _, k in items])
    assert 0.0 <= expected_calibration_error(confidence, correct, 10) <= 1.0 + 1e-12


@given(st.lists(st.integers(0, 3), min_size=1, max_size=30))
def test_brier_of_a_certain_correct_forecast_is_zero_and_is_at_most_two(true: list[int]) -> None:
    truth = np.array(true)
    assert multiclass_brier(np.eye(4)[truth], truth) == pytest.approx(0.0)
    assert multiclass_brier(np.eye(4)[(truth + 1) % 4], truth) == pytest.approx(2.0)
