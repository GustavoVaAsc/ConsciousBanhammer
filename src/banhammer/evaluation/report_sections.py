"""The sections of the evaluation report, read off a model's bootstrap result and its data.

Functional module: stateless derivations from a `ModelEstimate` and the arrays it was computed on.

Each function returns a record that pairs the intervals of the bootstrap with the plain counts
they rest on, so a reader of the report sees how many pairs lie behind a number.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from banhammer.core.constants import Verdict
from banhammer.evaluation.constants import (
    EXPOSED_GROUP,
    FAIRNESS_GAP_METRICS,
    GATE_CLASS_VERDICTS,
    GATE_CLASSES,
    HEADLINE_METRICS,
    REFERENCE_GROUP,
    FairnessGroup,
    HeadlineClass,
    Metric,
    OptionalColumn,
)
from banhammer.evaluation.evaluation_data import EvaluationData, ObjectArray
from banhammer.evaluation.metrics import (
    FloatArray,
    IntArray,
    calibration_bins,
    effective_sample_size,
)
from banhammer.evaluation.records import MetricInterval, ModelEstimate
from banhammer.evaluation.report_records import (
    CalibrationBin,
    ClassResult,
    GroupFairness,
    ModelCalibration,
    ModelHeadline,
    SourceSummary,
    WeightingSummary,
)


def headline_result(model: str, estimate: ModelEstimate, data: EvaluationData) -> ModelHeadline:
    """The headline verdict results: V0, V1 and V2-or-higher, and V3 alone (D44, section 5)."""
    intervals = _by_metric(estimate)
    return ModelHeadline(
        model=model,
        accuracy=intervals[Metric.ACCURACY],
        verdict_qwk=intervals[Metric.VERDICT_QWK],
        macro_f1=intervals[Metric.MACRO_F1_HEADLINE],
        gate_classes=tuple(
            _class_result(verdict_class, verdicts, intervals, data)
            for verdict_class, verdicts in zip(GATE_CLASSES, GATE_CLASS_VERDICTS, strict=True)
        ),
        v3=_class_result(HeadlineClass.V3, (Verdict.V3.ordinal,), intervals, data),
    )


def fairness_results(
    model: str, estimate: ModelEstimate, data: EvaluationData
) -> tuple[GroupFairness, ...]:
    """The false-positive-rate gap of each fairness slice, with its gold-V0 group sizes."""
    intervals = _by_metric(estimate)
    codes = {
        FairnessGroup.IDENTITY: data.inputs.identity_group,
        FairnessGroup.DIALECT: data.inputs.dialect_group,
    }
    negative = data.inputs.true_verdict == Verdict.V0.ordinal
    return tuple(
        GroupFairness(
            model=model,
            group=group,
            gap=intervals[metric],
            n_exposed=int((negative & (codes[group] == EXPOSED_GROUP)).sum()),
            n_reference=int((negative & (codes[group] == REFERENCE_GROUP)).sum()),
        )
        for group, metric in FAIRNESS_GAP_METRICS.items()
    )


def calibration_result(
    model: str, estimate: ModelEstimate, data: EvaluationData, n_bins: int
) -> ModelCalibration:
    """ECE and Brier score with their intervals, and the reliability table of `n_bins` bins."""
    intervals = _by_metric(estimate)
    inputs = data.inputs
    scored = inputs.probability_scored
    confidence = inputs.probabilities[np.arange(data.size), inputs.pred_verdict][scored]
    correct = (inputs.true_verdict == inputs.pred_verdict)[scored]
    bins = calibration_bins(confidence, correct, n_bins, inputs.weights[scored])
    total = bins.weight.sum()
    return ModelCalibration(
        model=model,
        n_scored=int(scored.sum()),
        ece=intervals[Metric.ECE],
        brier=intervals[Metric.BRIER],
        bins=tuple(
            CalibrationBin(
                lower=index / n_bins,
                upper=(index + 1) / n_bins,
                n_pairs=int(bins.count[index]),
                weight_share=float(bins.weight[index] / total) if total > 0 else 0.0,
                mean_confidence=_ratio(bins.confidence_sum[index], bins.weight[index]),
                accuracy=_ratio(bins.correct_sum[index], bins.weight[index]),
            )
            for index in range(n_bins)
        ),
    )


def weighting_summary(data: EvaluationData) -> WeightingSummary:
    """Whether the weights differ from 1, Kish's effective sample size, and the share per source."""
    weights = data.inputs.weights
    sources = data.attributes.get(OptionalColumn.SOURCE)
    return WeightingSummary(
        weighted=bool((weights != 1.0).any()),
        effective_sample_size=effective_sample_size(weights),
        sources=() if sources is None else _source_summaries(sources, weights),
    )


def _by_metric(estimate: ModelEstimate) -> Mapping[Metric, MetricInterval]:
    return {interval.metric: interval for interval in estimate.metrics}


def _class_result(
    verdict_class: HeadlineClass,
    verdicts: Sequence[int],
    intervals: Mapping[Metric, MetricInterval],
    data: EvaluationData,
) -> ClassResult:
    metrics = HEADLINE_METRICS[verdict_class]
    return ClassResult(
        verdict_class=verdict_class,
        n_gold=_count_in(data.inputs.true_verdict, verdicts),
        n_predicted=_count_in(data.inputs.pred_verdict, verdicts),
        precision=intervals[metrics.precision],
        recall=intervals[metrics.recall],
        f1=intervals[metrics.f1],
    )


def _count_in(verdicts: IntArray, wanted: Sequence[int]) -> int:
    return int(np.isin(verdicts, wanted).sum())


def _ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator > 0 else None


def _source_summaries(sources: ObjectArray, weights: FloatArray) -> tuple[SourceSummary, ...]:
    total = weights.sum()
    return tuple(
        SourceSummary(
            source=str(source),
            n_pairs=int((sources == source).sum()),
            weight_share=float(weights[sources == source].sum() / total),
        )
        for source in sorted({str(item) for item in sources})
    )
