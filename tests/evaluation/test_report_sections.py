import numpy as np
import pytest

from banhammer.evaluation import (
    ClusterBootstrap,
    Column,
    EvaluationData,
    FairnessGroup,
    HeadlineClass,
    Metric,
    MetricSuite,
    ModelEstimate,
    parse_frame,
)
from banhammer.evaluation.report_sections import (
    calibration_result,
    fairness_results,
    headline_result,
    weighting_summary,
)
from evaluation_frames import SETTINGS, prediction_frame, verdict_rows, with_sampling

GOLD = ["V0", "V0", "V0", "V1", "V1", "V2", "V2", "V3", "V3", "V3"]
PRED = ["V0", "V0", "V1", "V1", "V2", "V2", "V3", "V3", "V3", "V2"]


def estimate(data: EvaluationData) -> ModelEstimate:
    result = ClusterBootstrap(SETTINGS, MetricSuite(SETTINGS.calibration_bins)).run(
        {"m": data}, np.random.default_rng(0)
    )
    return result.models[0]


def verdict_data() -> EvaluationData:
    rows = verdict_rows(GOLD, PRED)
    for index, row in enumerate(rows):
        row[Column.RULESET_ID] = f"r{index % 3}"
        row[Column.CHANNEL_ID] = f"c{index % 5}"
    return parse_frame(prediction_frame(rows))


def test_the_headline_has_the_three_gate_classes_and_v3_alone() -> None:
    data = verdict_data()
    headline = headline_result("m", estimate(data), data)
    assert headline.model == "m"
    assert [item.verdict_class for item in headline.gate_classes] == [
        HeadlineClass.V0,
        HeadlineClass.V1,
        HeadlineClass.V2_PLUS,
    ]
    assert headline.v3.verdict_class is HeadlineClass.V3


def test_the_class_results_hold_the_estimates_and_the_unweighted_counts() -> None:
    data = verdict_data()
    headline = headline_result("m", estimate(data), data)
    v2_plus = headline.gate_classes[2]
    assert (v2_plus.n_gold, v2_plus.n_predicted) == (5, 6)
    assert v2_plus.precision.metric is Metric.PRECISION_V2_PLUS
    assert v2_plus.precision.estimate == pytest.approx(5 / 6)
    assert v2_plus.f1.estimate == pytest.approx(10 / 11)
    assert (headline.v3.n_gold, headline.v3.n_predicted) == (3, 3)
    assert headline.v3.recall.estimate == pytest.approx(2 / 3)
    assert headline.v3.precision.lower is not None
    assert headline.accuracy.estimate == pytest.approx(0.6)
    assert headline.macro_f1.metric is Metric.MACRO_F1_HEADLINE


def test_the_counts_ignore_the_weights_and_the_estimates_do_not() -> None:
    rows = verdict_rows(GOLD, PRED)
    for index, row in enumerate(rows):
        row[Column.RULESET_ID] = f"r{index % 3}"
    weights = [5.0 if gold == "V0" else 1.0 for gold in GOLD]
    data = parse_frame(with_sampling(prediction_frame(rows), weights=weights))
    headline = headline_result("m", estimate(data), data)
    assert headline.gate_classes[0].n_gold == 3
    assert headline.accuracy.estimate == pytest.approx(14 / 22)


def fairness_data() -> EvaluationData:
    def row(group: str, pred: str, gold: str = "V0") -> dict[str, object]:
        return {
            Column.IDENTITY_GROUP: group,
            Column.GOLD_VERDICT: gold,
            Column.PRED_VERDICT: pred,
        }

    rows = [
        row("identity_mention", "V1"),
        row("identity_mention", "V0"),
        row("identity_mention", "V2", gold="V2"),
        row("neutral", "V0"),
        row("neutral", "V0"),
        row("neutral", "V0"),
    ]
    return parse_frame(prediction_frame(rows))


def test_a_fairness_gap_comes_with_the_negative_pairs_of_each_group() -> None:
    data = fairness_data()
    results = fairness_results("m", estimate(data), data)
    assert [item.group for item in results] == [FairnessGroup.IDENTITY, FairnessGroup.DIALECT]
    identity, dialect = results
    assert identity.gap.metric is Metric.FPR_GAP_IDENTITY
    assert identity.gap.estimate == pytest.approx(0.5)
    assert (identity.n_exposed, identity.n_reference) == (2, 3)
    assert dialect.gap.estimate is None
    assert (dialect.n_exposed, dialect.n_reference) == (0, 0)


def probability_data() -> EvaluationData:
    def row(gold: str, pred: str, confidence: float) -> dict[str, object]:
        rest = (1.0 - confidence) / 3
        values = {"V0": rest, "V1": rest, "V2": rest, "V3": rest} | {pred: confidence}
        return {
            Column.GOLD_VERDICT: gold,
            Column.PRED_VERDICT: pred,
            Column.PROBABILITY_V0: values["V0"],
            Column.PROBABILITY_V1: values["V1"],
            Column.PROBABILITY_V2: values["V2"],
            Column.PROBABILITY_V3: values["V3"],
        }

    rows = [
        row("V0", "V0", 0.95),
        row("V0", "V0", 0.9),
        row("V1", "V0", 0.85),
        row("V1", "V1", 0.55),
        {Column.GOLD_VERDICT: "V2", Column.PRED_VERDICT: "V2"},
    ]
    return parse_frame(prediction_frame(rows))


def test_the_calibration_has_ece_brier_and_the_reliability_bins() -> None:
    data = probability_data()
    calibration = calibration_result("m", estimate(data), data, n_bins=10)
    assert calibration.n_scored == 4
    assert calibration.ece.metric is Metric.ECE
    assert calibration.ece.estimate == pytest.approx((0.05 + 0.75 + 0.45) / 4)
    assert calibration.brier.metric is Metric.BRIER
    assert len(calibration.bins) == 10
    assert [(item.lower, item.upper) for item in calibration.bins[:2]] == [
        (pytest.approx(0.0), pytest.approx(0.1)),
        (pytest.approx(0.1), pytest.approx(0.2)),
    ]
    top, upper_middle = calibration.bins[9], calibration.bins[8]
    assert (top.n_pairs, top.weight_share) == (1, pytest.approx(0.25))
    assert (top.mean_confidence, top.accuracy) == (pytest.approx(0.95), pytest.approx(1.0))
    assert (upper_middle.n_pairs, upper_middle.weight_share) == (2, pytest.approx(0.5))
    assert upper_middle.mean_confidence == pytest.approx(0.875)
    assert upper_middle.accuracy == pytest.approx(0.5)
    empty = calibration.bins[0]
    assert (empty.n_pairs, empty.mean_confidence, empty.accuracy) == (0, None, None)
    assert sum(item.weight_share for item in calibration.bins) == pytest.approx(1.0)


def test_a_model_without_probabilities_has_an_empty_calibration() -> None:
    data = verdict_data()
    calibration = calibration_result("m", estimate(data), data, n_bins=5)
    assert calibration.n_scored == 0
    assert calibration.ece.estimate is None
    assert all(item.n_pairs == 0 and item.weight_share == 0.0 for item in calibration.bins)


def test_an_unweighted_evaluation_has_an_effective_sample_size_of_the_pairs() -> None:
    summary = weighting_summary(verdict_data())
    assert (summary.weighted, summary.effective_sample_size, summary.sources) == (False, 10.0, ())


def test_weights_lower_the_effective_sample_size_and_each_source_has_its_share() -> None:
    rows = verdict_rows(["V0"] * 4, ["V0"] * 4)
    frame = with_sampling(
        prediction_frame(rows), weights=[1.0, 1.0, 3.0, 3.0], sources=["a", "a", "b", "b"]
    )
    summary = weighting_summary(parse_frame(frame))
    assert summary.weighted
    assert summary.effective_sample_size == pytest.approx(64 / 20)
    assert [(item.source, item.n_pairs) for item in summary.sources] == [("a", 2), ("b", 2)]
    assert [item.weight_share for item in summary.sources] == pytest.approx([0.25, 0.75])
