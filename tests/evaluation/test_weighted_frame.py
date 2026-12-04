import polars as pl
import pytest

from banhammer.evaluation import (
    Column,
    DerivedColumn,
    InvalidFrameError,
    Metric,
    MetricSuite,
    OptionalColumn,
    Split,
    parse_frame,
)
from evaluation_frames import prediction_frame, verdict_rows, with_sampling

GOLD = ["V0", "V0", "V0", "V1", "V1", "V2", "V2", "V3", "V3", "V3"]
PRED = ["V0", "V0", "V1", "V1", "V2", "V2", "V3", "V3", "V3", "V2"]
SUITE = MetricSuite(calibration_bins=10)
PAIR = verdict_rows(["V0", "V1"], ["V0", "V1"])


def compute(frame: pl.DataFrame) -> dict[Metric, float]:
    return SUITE.compute(parse_frame(frame).inputs)


def test_without_a_weight_column_every_pair_weighs_one() -> None:
    data = parse_frame(prediction_frame(verdict_rows(GOLD, PRED)))
    assert data.inputs.weights.tolist() == [1.0] * 10
    assert OptionalColumn.WEIGHT not in data.attributes


def test_the_weight_column_is_read_as_floats() -> None:
    frame = with_sampling(prediction_frame(PAIR), weights=[2.0, 0.5])
    assert parse_frame(frame).inputs.weights.tolist() == [2.0, 0.5]


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), None])
def test_a_weight_that_is_not_positive_and_finite_is_rejected_by_count(bad: float | None) -> None:
    frame = with_sampling(prediction_frame(PAIR), weights=[1.0, bad])
    with pytest.raises(InvalidFrameError, match="column 'weight' holds 1"):
        parse_frame(frame)


def test_a_non_numeric_weight_is_rejected() -> None:
    frame = with_sampling(prediction_frame(PAIR), weights=["heavy", "light"])
    with pytest.raises(InvalidFrameError, match="column 'weight' is not numeric"):
        parse_frame(frame)


def test_the_source_column_becomes_a_slice_attribute_and_may_not_hold_nulls() -> None:
    data = parse_frame(with_sampling(prediction_frame(PAIR), sources=["discord", "civil"]))
    assert data.attributes[OptionalColumn.SOURCE].tolist() == ["discord", "civil"]
    with pytest.raises(InvalidFrameError, match="column 'source' holds 1 nulls"):
        parse_frame(with_sampling(prediction_frame(PAIR), sources=["discord", None]))


def test_the_heldout_ruleset_attribute_names_the_ruleset_of_held_out_pairs_only() -> None:
    rows = [
        {Column.RULESET_ID: "a", Column.SPLIT: Split.HELD_OUT},
        {Column.RULESET_ID: "a", Column.SPLIT: Split.SEEN},
        {Column.RULESET_ID: "b", Column.SPLIT: Split.HELD_OUT},
    ]
    data = parse_frame(prediction_frame(rows))
    assert data.attributes[DerivedColumn.HELDOUT_RULESET].tolist() == ["a", None, "b"]


def test_every_metric_is_unchanged_by_a_constant_weight() -> None:
    plain = compute(prediction_frame(verdict_rows(GOLD, PRED)))
    for constant in (1.0, 3.5):
        frame = prediction_frame(verdict_rows(GOLD, PRED))
        weighted = compute(with_sampling(frame, weights=[constant] * 10))
        assert weighted == pytest.approx(plain, nan_ok=True)


def test_an_integer_weight_is_the_same_as_repeating_the_pair() -> None:
    weights = [1, 2, 1, 3, 1, 1, 2, 1, 2, 1]
    weighted = compute(with_sampling(prediction_frame(verdict_rows(GOLD, PRED)), weights=weights))
    repeated_gold = [g for g, w in zip(GOLD, weights, strict=True) for _ in range(w)]
    repeated_pred = [p for p, w in zip(PRED, weights, strict=True) for _ in range(w)]
    repeated = compute(prediction_frame(verdict_rows(repeated_gold, repeated_pred)))
    assert weighted == pytest.approx(repeated, nan_ok=True)


def test_a_weighted_prevalence_is_the_importance_weighted_share_of_gold_v0() -> None:
    gold = ["V0", "V0", "V1", "V1"]
    frame = prediction_frame(verdict_rows(gold, gold))
    weighted = with_sampling(frame, weights=[10.0, 10.0, 1.0, 1.0])
    assert compute(weighted)[Metric.V0_PREVALENCE] == pytest.approx(20 / 22)


def test_the_headline_classes_merge_v2_and_v3() -> None:
    values = compute(prediction_frame(verdict_rows(GOLD, PRED)))
    assert values[Metric.PRECISION_V2_PLUS] == pytest.approx(5 / 6)
    assert values[Metric.RECALL_V2_PLUS] == pytest.approx(1.0)
    assert values[Metric.F1_V2_PLUS] == pytest.approx(10 / 11)
    assert values[Metric.F1_V0] == pytest.approx(0.8)
    assert values[Metric.F1_V1] == pytest.approx(0.5)
    assert values[Metric.F1_V3] == pytest.approx(2 / 3)
    assert values[Metric.MACRO_F1_HEADLINE] == pytest.approx((0.8 + 0.5 + 10 / 11) / 3)


def test_the_gap_and_citation_accuracy_take_the_weights() -> None:
    rows = [
        {Column.IDENTITY_GROUP: "identity_mention", Column.PRED_VERDICT: "V1"},
        {Column.IDENTITY_GROUP: "identity_mention", Column.PRED_VERDICT: "V0"},
        {Column.IDENTITY_GROUP: "neutral", Column.PRED_VERDICT: "V0"},
        {Column.IDENTITY_GROUP: "neutral", Column.PRED_VERDICT: "V1"},
    ]
    frame = with_sampling(prediction_frame(rows), weights=[3.0, 1.0, 1.0, 1.0])
    assert compute(frame)[Metric.FPR_GAP_IDENTITY] == pytest.approx(0.75 - 0.5)
    cited = [
        {Column.GOLD_RULE: "a", Column.PRED_RULE: "a"},
        {Column.GOLD_RULE: "a", Column.PRED_RULE: "b"},
    ]
    frame = with_sampling(prediction_frame(cited), weights=[1.0, 3.0])
    assert compute(frame)[Metric.CITATION_ACCURACY] == pytest.approx(0.25)


def test_weighted_calibration_by_hand() -> None:
    probabilities = {
        Column.PROBABILITY_V0: 0.9,
        Column.PROBABILITY_V1: 0.1,
        Column.PROBABILITY_V2: 0.0,
        Column.PROBABILITY_V3: 0.0,
    }
    rows = [
        {Column.PRED_VERDICT: "V0", **probabilities},
        {Column.GOLD_VERDICT: "V1", Column.PRED_VERDICT: "V0", **probabilities},
    ]
    values = compute(with_sampling(prediction_frame(rows), weights=[1.0, 3.0]))
    assert values[Metric.ECE] == pytest.approx(abs(1.0 - 0.9 * 4.0) / 4.0)
    assert values[Metric.BRIER] == pytest.approx((0.02 + 3 * (0.81 + 0.81)) / 4)


def contrast_rows() -> list[dict[str, object]]:
    return [
        {Column.CONTRAST_PAIR_ID: "x", Column.RULESET_ID: "lenient"},
        {Column.CONTRAST_PAIR_ID: "x", Column.RULESET_ID: "strict"},
        {Column.CONTRAST_PAIR_ID: "y", Column.RULESET_ID: "lenient"},
        {Column.CONTRAST_PAIR_ID: "y", Column.RULESET_ID: "strict"},
    ]


def test_the_two_pairs_of_a_contrast_pair_may_carry_the_same_weight() -> None:
    frame = with_sampling(prediction_frame(contrast_rows()), weights=[2.0, 2.0, 5.0, 5.0])
    assert parse_frame(frame).inputs.contrast_member.all()


def test_contrast_pairs_whose_members_carry_different_weights_are_rejected_by_count() -> None:
    frame = with_sampling(prediction_frame(contrast_rows()), weights=[2.0, 3.0, 5.0, 6.0])
    with pytest.raises(InvalidFrameError, match="2 contrast pair"):
        parse_frame(frame)


def test_without_weights_the_contrast_members_always_agree() -> None:
    assert parse_frame(prediction_frame(contrast_rows())).inputs.contrast_member.all()
