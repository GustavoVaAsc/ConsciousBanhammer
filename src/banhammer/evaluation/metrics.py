"""Metric formulas of proposal 7.3 on NumPy arrays: confusion matrix, F1, kappa, ECE and Brier.

Functional module: stateless formulas on arrays, with no state and nothing to inject.

Every formula takes class labels as integers `0..K-1` and returns `nan` where the quantity is
undefined (an empty set, a class that is never predicted, a zero denominator), never raising and
never substituting zero, so a caller can tell "bad" from "not defined here".
"""

import numpy as np
import numpy.typing as npt

from banhammer.evaluation.constants import Weighting

type IntArray = npt.NDArray[np.intp]
type BoolArray = npt.NDArray[np.bool_]
type FloatArray = npt.NDArray[np.float64]


def rate(hits: BoolArray) -> float:
    """The share of true entries, or `nan` for an empty array."""
    return float(hits.mean()) if hits.size else float("nan")


def accuracy(true: IntArray, pred: IntArray) -> float:
    """Share of positions where the prediction equals the truth (proposal 7.3, primary)."""
    return rate(true == pred)


def confusion_matrix(true: IntArray, pred: IntArray, n_classes: int) -> IntArray:
    """Counts with the true class on the rows and the predicted class on the columns."""
    cells = np.bincount(true * n_classes + pred, minlength=n_classes**2)
    return cells.reshape(n_classes, n_classes)


def precision_recall(confusion: IntArray) -> tuple[FloatArray, FloatArray]:
    """Per-class precision and recall; `nan` for a class never predicted or never true."""
    hits = np.diag(confusion)
    return _safe_divide(hits, confusion.sum(axis=0)), _safe_divide(hits, confusion.sum(axis=1))


def macro_f1(confusion: IntArray) -> float:
    """Unweighted mean of the per-class F1 over the classes that occur in the truth or the output.

    A class that is neither true nor predicted has no F1 and does not count as a zero, so a slice
    without V3 is not penalised for it.
    """
    hits = np.diag(confusion)
    f1 = _safe_divide(2 * hits, confusion.sum(axis=0) + confusion.sum(axis=1))
    return _mean_defined(f1)


def weighted_kappa(confusion: IntArray, weighting: Weighting) -> float:
    """Cohen's kappa of a confusion matrix; quadratic weighting gives equation 1 of the proposal.

    kappa = 1 - sum(w * observed) / sum(w * expected), with expected counts from the margins and
    the weight `(i - j)^2 / (K - 1)^2` (quadratic) or 1 for any disagreement (none).
    """
    total = confusion.sum()
    if not total:
        return float("nan")
    n_classes = confusion.shape[0]
    distance = np.abs(np.subtract.outer(np.arange(n_classes), np.arange(n_classes)))
    if weighting is Weighting.QUADRATIC:
        weights = distance**2 / (n_classes - 1) ** 2
    else:
        weights = (distance > 0).astype(np.float64)
    expected = np.outer(confusion.sum(axis=1), confusion.sum(axis=0)) / total
    expected_disagreement = (weights * expected).sum()
    if not expected_disagreement:
        return float("nan")
    return float(1.0 - (weights * confusion).sum() / expected_disagreement)


def expected_calibration_error(confidence: FloatArray, correct: BoolArray, n_bins: int) -> float:
    """Top-label expected calibration error over `n_bins` equal-width bins (D9).

    The sum over bins of the share of items in the bin times |accuracy - mean confidence|. A bin
    is `(lo, hi]` and the first one also holds a confidence of exactly 0.
    """
    if not confidence.size:
        return float("nan")
    bins = np.clip(np.ceil(confidence * n_bins).astype(np.intp) - 1, 0, n_bins - 1)
    confidence_sum = np.bincount(bins, weights=confidence, minlength=n_bins)
    correct_sum = np.bincount(bins, weights=correct, minlength=n_bins)
    return float(np.abs(correct_sum - confidence_sum).sum() / confidence.size)


def multiclass_brier(probabilities: FloatArray, true: IntArray) -> float:
    """Mean over items of the squared distance between the probabilities and the one-hot truth."""
    if not true.size:
        return float("nan")
    one_hot = np.eye(probabilities.shape[1])[true]
    return float(((probabilities - one_hot) ** 2).sum(axis=1).mean())


def _safe_divide(numerator: IntArray, denominator: IntArray) -> FloatArray:
    quotient = np.full(numerator.shape, np.nan)
    np.divide(numerator, denominator, out=quotient, where=denominator > 0)
    return quotient


def _mean_defined(values: FloatArray) -> float:
    defined = values[~np.isnan(values)]
    return float(defined.mean()) if defined.size else float("nan")
