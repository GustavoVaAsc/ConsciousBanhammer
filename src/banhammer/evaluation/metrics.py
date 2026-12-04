"""Metric formulas of proposal 7.3 on NumPy arrays: confusion matrix, F1, kappa, ECE and Brier.

Functional module: stateless formulas on arrays, with no state and nothing to inject.

Every formula takes class labels as integers `0..K-1` and returns `nan` where the quantity is
undefined (an empty set, a class that is never predicted, a zero denominator), never raising and
never substituting zero, so a caller can tell "bad" from "not defined here".

Every formula that counts pairs takes optional per-pair weights (importance weights, the inverse of
the probability that a pair entered the sample, D44). A formula that gets none counts each pair
once, and a weight of `k` is the same as `k` copies of the pair, so only the ratios of the weights
matter.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from banhammer.evaluation.constants import Weighting

type IntArray = npt.NDArray[np.intp]
type BoolArray = npt.NDArray[np.bool_]
type FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class CalibrationBins:
    """Per confidence bin: the weight, the summed weighted confidence and correctness, the count."""

    weight: FloatArray
    confidence_sum: FloatArray
    correct_sum: FloatArray
    count: IntArray


def rate(hits: BoolArray, weights: FloatArray | None = None) -> float:
    """The (weighted) share of true entries, or `nan` for an empty array or weights of 0."""
    if not hits.size:
        return float("nan")
    if weights is None:
        return float(hits.mean())
    total = weights.sum()
    return float(weights[hits].sum() / total) if total > 0 else float("nan")


def accuracy(true: IntArray, pred: IntArray, weights: FloatArray | None = None) -> float:
    """Share of positions where the prediction equals the truth (proposal 7.3, primary)."""
    return rate(true == pred, weights)


def confusion_matrix(
    true: IntArray, pred: IntArray, n_classes: int, weights: FloatArray | None = None
) -> FloatArray:
    """Weights (counts if none) with the true class on the rows and the predicted on the columns."""
    cells = np.bincount(true * n_classes + pred, weights=weights, minlength=n_classes**2)
    return cells.reshape(n_classes, n_classes).astype(np.float64)


def merge_classes(confusion: FloatArray, groups: Sequence[Sequence[int]]) -> FloatArray:
    """The confusion matrix of the classes `groups` make when each group is one class.

    With `M` the indicator of which class belongs to which group (one row per group), the merged
    matrix is `M @ confusion @ M.T`: the rows and then the columns of a group are summed.
    """
    membership = np.zeros((len(groups), confusion.shape[0]))
    for group, members in enumerate(groups):
        membership[group, list(members)] = 1.0
    return membership @ confusion @ membership.T


def effective_sample_size(weights: FloatArray) -> float:
    """Kish's `(sum w)^2 / sum w^2`: how many equally weighted pairs carry as much information.

    It is the number of pairs for equal weights and 0 for no pair.
    """
    squares = float((weights**2).sum())
    return float(weights.sum() ** 2 / squares) if squares > 0.0 else 0.0


def precision_recall(confusion: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Per-class precision and recall; `nan` for a class never predicted or never true."""
    hits = np.diag(confusion)
    return _safe_divide(hits, confusion.sum(axis=0)), _safe_divide(hits, confusion.sum(axis=1))


def f1_per_class(confusion: FloatArray) -> FloatArray:
    """Per-class F1; `nan` for a class that is neither true nor predicted."""
    hits = np.diag(confusion)
    return _safe_divide(2 * hits, confusion.sum(axis=0) + confusion.sum(axis=1))


def macro_f1(confusion: FloatArray) -> float:
    """Unweighted mean of the per-class F1 over the classes that occur in the truth or the output.

    A class that is neither true nor predicted has no F1 and does not count as a zero, so a slice
    without V3 is not penalised for it.
    """
    return _mean_defined(f1_per_class(confusion))


def weighted_kappa(confusion: FloatArray, weighting: Weighting) -> float:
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


def calibration_bins(
    confidence: FloatArray,
    correct: BoolArray,
    n_bins: int,
    weights: FloatArray | None = None,
) -> CalibrationBins:
    """The items split into `n_bins` equal-width confidence bins, each `(lo, hi]` (D9).

    The first bin also holds a confidence of exactly 0.
    """
    weights = np.ones(confidence.size) if weights is None else weights
    bins = np.clip(np.ceil(confidence * n_bins).astype(np.intp) - 1, 0, n_bins - 1)
    return CalibrationBins(
        weight=np.bincount(bins, weights=weights, minlength=n_bins),
        confidence_sum=np.bincount(bins, weights=confidence * weights, minlength=n_bins),
        correct_sum=np.bincount(bins, weights=correct * weights, minlength=n_bins),
        count=np.bincount(bins, minlength=n_bins),
    )


def expected_calibration_error(
    confidence: FloatArray,
    correct: BoolArray,
    n_bins: int,
    weights: FloatArray | None = None,
) -> float:
    """Top-label expected calibration error over `n_bins` equal-width bins (D9).

    The sum over bins of the share of items in the bin times |accuracy - mean confidence|, the
    share being that of the weights.
    """
    bins = calibration_bins(confidence, correct, n_bins, weights)
    total = bins.weight.sum()
    if not confidence.size or total <= 0:
        return float("nan")
    return float(np.abs(bins.correct_sum - bins.confidence_sum).sum() / total)


def multiclass_brier(
    probabilities: FloatArray, true: IntArray, weights: FloatArray | None = None
) -> float:
    """Mean over items of the squared distance between the probabilities and the one-hot truth."""
    if not true.size:
        return float("nan")
    one_hot = np.eye(probabilities.shape[1])[true]
    distance = ((probabilities - one_hot) ** 2).sum(axis=1)
    if weights is None:
        return float(distance.mean())
    total = weights.sum()
    return float((distance * weights).sum() / total) if total > 0 else float("nan")


def _safe_divide(numerator: FloatArray, denominator: FloatArray) -> FloatArray:
    quotient = np.full(numerator.shape, np.nan)
    np.divide(numerator, denominator, out=quotient, where=denominator > 0)
    return quotient


def _mean_defined(values: FloatArray) -> float:
    defined = values[~np.isnan(values)]
    return float(defined.mean()) if defined.size else float("nan")
