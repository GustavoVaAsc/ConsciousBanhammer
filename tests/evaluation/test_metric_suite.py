import numpy as np
import pytest

from banhammer.evaluation import Column, Metric, MetricSuite
from evaluation_frames import parsed, verdict_rows

GOLD = ["V0", "V0", "V0", "V1", "V1", "V2", "V2", "V3", "V3", "V3"]
PRED = ["V0", "V0", "V1", "V1", "V2", "V2", "V3", "V3", "V3", "V2"]
SUITE = MetricSuite(calibration_bins=10)


def compute(rows: list[dict[str, object]]) -> dict[Metric, float]:
    return SUITE.compute(parsed(rows).inputs)


def test_every_metric_is_returned_in_enum_order() -> None:
    assert list(compute(verdict_rows(GOLD, PRED))) == list(Metric)


def test_verdict_metrics_by_hand() -> None:
    values = compute(verdict_rows(GOLD, PRED))
    assert values[Metric.ACCURACY] == pytest.approx(0.6)
    assert values[Metric.VERDICT_QWK] == pytest.approx(23 / 27)
    assert values[Metric.MACRO_F1] == pytest.approx((0.8 + 0.5 + 0.4 + 2 / 3) / 4)
    assert values[Metric.V0_PREVALENCE] == pytest.approx(0.3)
    assert values[Metric.PRECISION_V2] == pytest.approx(1 / 3)
    assert values[Metric.RECALL_V0] == pytest.approx(2 / 3)
    assert values[Metric.PRECISION_V3] == pytest.approx(2 / 3)
    assert values[Metric.RECALL_V3] == pytest.approx(2 / 3)


def test_metrics_without_their_inputs_are_undefined() -> None:
    values = compute(verdict_rows(GOLD, PRED))
    for metric in (
        Metric.SEVERITY_QWK,
        Metric.CITATION_ACCURACY,
        Metric.CONTRAST_PAIR_ACCURACY,
        Metric.FPR_GAP_IDENTITY,
        Metric.FPR_GAP_DIALECT,
        Metric.ECE,
        Metric.BRIER,
    ):
        assert np.isnan(values[metric]), metric


def test_severity_kappa_uses_the_scored_pairs_only() -> None:
    rows = [
        {Column.GOLD_SEVERITY: 0, Column.PRED_SEVERITY: 0},
        {Column.GOLD_SEVERITY: 1, Column.PRED_SEVERITY: 1},
        {Column.GOLD_SEVERITY: 2, Column.PRED_SEVERITY: 2},
        {Column.GOLD_SEVERITY: 3, Column.PRED_SEVERITY: 3},
        {Column.GOLD_SEVERITY: 3, Column.PRED_SEVERITY: None},
    ]
    assert compute(rows)[Metric.SEVERITY_QWK] == pytest.approx(1.0)


def test_citation_accuracy_counts_pairs_with_a_gold_rule() -> None:
    rows = [
        {Column.GOLD_RULE: "a", Column.PRED_RULE: "a"},
        {Column.GOLD_RULE: "b", Column.PRED_RULE: "a"},
        {Column.GOLD_RULE: "c", Column.PRED_RULE: None},
        {Column.GOLD_RULE: "c", Column.PRED_RULE: "c"},
        {Column.GOLD_RULE: None, Column.PRED_RULE: "c"},
    ]
    assert compute(rows)[Metric.CITATION_ACCURACY] == pytest.approx(0.5)


def test_a_contrast_pair_under_two_rulesets_is_solved_only_when_both_verdicts_are_right() -> None:
    def pair(name: str, preds: tuple[str, str]) -> list[dict[str, object]]:
        return [
            {
                Column.CONTRAST_PAIR_ID: name,
                Column.RULESET_ID: ruleset,
                Column.GOLD_VERDICT: gold,
                Column.PRED_VERDICT: pred,
            }
            for ruleset, gold, pred in zip(("lenient", "strict"), ("V0", "V2"), preds, strict=True)
        ]

    rows = [*pair("a", ("V0", "V2")), *pair("b", ("V0", "V0")), *pair("c", ("V2", "V0"))]
    assert compute(rows)[Metric.CONTRAST_PAIR_ACCURACY] == pytest.approx(1 / 3)


def test_the_identity_gap_is_the_false_positive_rate_of_the_mention_minus_the_neutral() -> None:
    def row(group: str, pred: str) -> dict[str, object]:
        return {Column.IDENTITY_GROUP: group, Column.PRED_VERDICT: pred}

    rows = [
        row("identity_mention", "V1"),
        row("identity_mention", "V0"),
        row("identity_mention", "V2"),
        row("identity_mention", "V0"),
        row("neutral", "V0"),
        row("neutral", "V0"),
        row("neutral", "V0"),
        row("neutral", "V1"),
        {Column.PRED_VERDICT: "V3"},
    ]
    assert compute(rows)[Metric.FPR_GAP_IDENTITY] == pytest.approx(0.5 - 0.25)


def test_the_dialect_gap_ignores_pairs_whose_gold_verdict_is_a_violation() -> None:
    def row(group: str, gold: str, pred: str) -> dict[str, object]:
        return {Column.DIALECT: group, Column.GOLD_VERDICT: gold, Column.PRED_VERDICT: pred}

    rows = [
        row("aae", "V0", "V1"),
        row("aae", "V0", "V0"),
        row("aae", "V2", "V2"),
        row("sae", "V0", "V0"),
        row("sae", "V0", "V0"),
        row("sae", "V3", "V0"),
    ]
    assert compute(rows)[Metric.FPR_GAP_DIALECT] == pytest.approx(0.5)


def test_a_gap_with_one_group_missing_is_undefined() -> None:
    rows = [{Column.IDENTITY_GROUP: "neutral", Column.PRED_VERDICT: "V1"}]
    assert np.isnan(compute(rows)[Metric.FPR_GAP_IDENTITY])


def probabilities(*values: float) -> dict[Column, float]:
    columns = (
        Column.PROBABILITY_V0,
        Column.PROBABILITY_V1,
        Column.PROBABILITY_V2,
        Column.PROBABILITY_V3,
    )
    return dict(zip(columns, values, strict=True))


def test_calibration_is_top_label_the_probability_of_the_predicted_most_probable_verdict() -> None:
    rows = [
        {Column.PRED_VERDICT: "V0", **probabilities(0.9, 0.1, 0.0, 0.0)},
        {Column.PRED_VERDICT: "V1", **probabilities(0.2, 0.8, 0.0, 0.0)},
        {Column.GOLD_VERDICT: "V1", Column.PRED_VERDICT: "V1", **probabilities(0.2, 0.6, 0.2, 0.0)},
        {Column.PRED_VERDICT: "V3"},
    ]
    values = compute(rows)
    assert values[Metric.ECE] == pytest.approx((0.1 + 0.8 + 0.4) / 3)
    assert values[Metric.BRIER] == pytest.approx((0.02 + 1.28 + 0.24) / 3)


def test_brier_by_hand_on_scored_pairs() -> None:
    rows = [
        {Column.PRED_VERDICT: "V0", **probabilities(0.7, 0.3, 0.0, 0.0)},
        {Column.GOLD_VERDICT: "V1", Column.PRED_VERDICT: "V1", **probabilities(0.2, 0.8, 0.0, 0.0)},
    ]
    assert compute(rows)[Metric.BRIER] == pytest.approx(0.13)
