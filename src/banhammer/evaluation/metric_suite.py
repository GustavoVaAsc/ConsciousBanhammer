"""The metrics of proposal 7.3 and 7.7, computed together for one set of evaluation pairs."""

import numpy as np

from banhammer.core.constants import Verdict
from banhammer.evaluation.constants import (
    EXPOSED_GROUP,
    F1_METRICS,
    GATE_CLASS_VERDICTS,
    HEADLINE_METRICS,
    N_SEVERITIES,
    N_VERDICTS,
    PRECISION_METRICS,
    RECALL_METRICS,
    REFERENCE_GROUP,
    HeadlineClass,
    Metric,
    Weighting,
)
from banhammer.evaluation.evaluation_data import MetricInputs
from banhammer.evaluation.metrics import (
    FloatArray,
    IntArray,
    accuracy,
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


class MetricSuite:
    """Computes every `Metric` for a set of pairs; a metric that is undefined there is `nan`.

    Contrast-pair accuracy is the share of solved pairs among the complete contrast pairs. The
    calibration error is top-label: the confidence of a pair is the probability of its predicted
    verdict, which the parser has checked is the most probable one.

    Every rate, count and mean is weighted by the pairs' importance weights (D44), which are all 1
    for a uniform sample. The headline classes merge V2 and V3 (`GATE_CLASSES`) and V3 is also
    scored alone, both through the same confusion matrix.
    """

    def __init__(self, calibration_bins: int) -> None:
        """Take the number of confidence bins of the expected calibration error (D9)."""
        self._calibration_bins = calibration_bins

    def compute(self, data: MetricInputs) -> dict[Metric, float]:
        """Every metric of `data`, keyed by `Metric` in the order of its members."""
        values = {
            **self._verdict_metrics(data),
            Metric.SEVERITY_QWK: self._severity_kappa(data),
            Metric.CITATION_ACCURACY: rate(
                data.citation_correct[data.citation_scored], data.weights[data.citation_scored]
            ),
            Metric.CONTRAST_PAIR_ACCURACY: rate(
                data.contrast_solved[data.contrast_member], data.weights[data.contrast_member]
            ),
            Metric.FPR_GAP_IDENTITY: self._false_positive_gap(data, data.identity_group),
            Metric.FPR_GAP_DIALECT: self._false_positive_gap(data, data.dialect_group),
            Metric.ECE: self._calibration_error(data),
            Metric.BRIER: self._brier(data),
        }
        return {metric: values[metric] for metric in Metric}

    @classmethod
    def _verdict_metrics(cls, data: MetricInputs) -> dict[Metric, float]:
        confusion = confusion_matrix(data.true_verdict, data.pred_verdict, N_VERDICTS, data.weights)
        precision, recall = precision_recall(confusion)
        f1 = f1_per_class(confusion)
        per_class = {
            **{
                PRECISION_METRICS[verdict]: float(precision[verdict.ordinal]) for verdict in Verdict
            },
            **{RECALL_METRICS[verdict]: float(recall[verdict.ordinal]) for verdict in Verdict},
            **{F1_METRICS[verdict]: float(f1[verdict.ordinal]) for verdict in Verdict},
        }
        return {
            Metric.ACCURACY: accuracy(data.true_verdict, data.pred_verdict, data.weights),
            Metric.VERDICT_QWK: weighted_kappa(confusion, Weighting.QUADRATIC),
            Metric.MACRO_F1: macro_f1(confusion),
            Metric.V0_PREVALENCE: rate(data.true_verdict == Verdict.V0.ordinal, data.weights),
            **per_class,
            **cls._headline_metrics(confusion),
        }

    @staticmethod
    def _headline_metrics(confusion: FloatArray) -> dict[Metric, float]:
        merged = merge_classes(confusion, GATE_CLASS_VERDICTS)
        precision, recall = precision_recall(merged)
        f1 = f1_per_class(merged)
        merged_class = HEADLINE_METRICS[HeadlineClass.V2_PLUS]
        return {
            merged_class.precision: float(precision[-1]),
            merged_class.recall: float(recall[-1]),
            merged_class.f1: float(f1[-1]),
            Metric.MACRO_F1_HEADLINE: macro_f1(merged),
        }

    @staticmethod
    def _severity_kappa(data: MetricInputs) -> float:
        scored = data.severity_scored
        confusion = confusion_matrix(
            data.true_severity[scored],
            data.pred_severity[scored],
            N_SEVERITIES,
            data.weights[scored],
        )
        return weighted_kappa(confusion, Weighting.QUADRATIC)

    @staticmethod
    def _false_positive_gap(data: MetricInputs, group: IntArray) -> float:
        negative = data.true_verdict == Verdict.V0.ordinal
        action = data.pred_verdict != Verdict.V0.ordinal
        in_exposed = negative & (group == EXPOSED_GROUP)
        in_reference = negative & (group == REFERENCE_GROUP)
        exposed = rate(action[in_exposed], data.weights[in_exposed])
        reference = rate(action[in_reference], data.weights[in_reference])
        return exposed - reference

    def _calibration_error(self, data: MetricInputs) -> float:
        scored = data.probability_scored
        confidence = data.probabilities[np.arange(data.size), data.pred_verdict][scored]
        correct = (data.true_verdict == data.pred_verdict)[scored]
        return expected_calibration_error(
            confidence, correct, self._calibration_bins, data.weights[scored]
        )

    @staticmethod
    def _brier(data: MetricInputs) -> float:
        scored = data.probability_scored
        return multiclass_brier(
            data.probabilities[scored], data.true_verdict[scored], data.weights[scored]
        )
