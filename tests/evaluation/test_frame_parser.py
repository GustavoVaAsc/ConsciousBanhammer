from typing import Any

import polars as pl
import pytest

from banhammer.evaluation import Column, EmptyEvaluationError, InvalidFrameError, parse_frame
from evaluation_frames import parsed, prediction_frame, verdict_rows


def parse_error(rows: list[dict[str, Any]], fragment: str) -> None:
    with pytest.raises(InvalidFrameError, match=fragment):
        parse_frame(prediction_frame(rows))


def test_verdicts_become_ordinals_and_rulesets_codes() -> None:
    data = parsed(
        [
            {Column.GOLD_VERDICT: "V3", Column.PRED_VERDICT: "V1", Column.RULESET_ID: "b"},
            {Column.GOLD_VERDICT: "V0", Column.PRED_VERDICT: "V2", Column.RULESET_ID: "a"},
        ]
    )
    assert data.inputs.true_verdict.tolist() == [3, 0]
    assert data.inputs.pred_verdict.tolist() == [1, 2]
    assert data.ruleset_codes.tolist() == [1, 0]
    assert data.size == 2
    assert data.n_rulesets == 2


def test_a_missing_column_is_named() -> None:
    frame = prediction_frame([{}]).drop(Column.DIALECT)
    with pytest.raises(InvalidFrameError, match="dialect"):
        parse_frame(frame)


def test_an_empty_frame_is_rejected() -> None:
    with pytest.raises(EmptyEvaluationError):
        parse_frame(prediction_frame([]))


@pytest.mark.parametrize(
    "column",
    [
        Column.RULESET_ID,
        Column.CHANNEL_ID,
        Column.GOLD_VERDICT,
        Column.PRED_VERDICT,
        Column.LANGUAGE,
    ],
)
def test_a_null_in_a_required_column_is_rejected(column: Column) -> None:
    parse_error([{column: None}], f"'{column}' holds 1 nulls")


@pytest.mark.parametrize(
    ("column", "value"),
    [
        (Column.GOLD_VERDICT, "V4"),
        (Column.PRED_VERDICT, "v0"),
        (Column.SPLIT, "validation"),
        (Column.CLUSTER_NOVELTY, "brand_new"),
        (Column.IDENTITY_GROUP, "other"),
        (Column.DIALECT, "creole"),
    ],
)
def test_a_value_outside_a_closed_set_is_rejected_by_count_not_by_value(
    column: Column, value: str
) -> None:
    with pytest.raises(InvalidFrameError) as raised:
        parse_frame(prediction_frame([{column: value}]))
    assert f"'{column}' holds 1 values" in str(raised.value)
    assert value not in str(raised.value)


def test_a_repeated_pair_id_is_rejected() -> None:
    frame = pl.concat([prediction_frame([{}]), prediction_frame([{}])])
    with pytest.raises(InvalidFrameError, match="repeated"):
        parse_frame(frame)


def test_severities_are_scored_only_where_both_are_known() -> None:
    data = parsed(
        [
            {Column.GOLD_SEVERITY: 2, Column.PRED_SEVERITY: 3},
            {Column.GOLD_SEVERITY: 1, Column.PRED_SEVERITY: None},
            {Column.GOLD_SEVERITY: None, Column.PRED_SEVERITY: 0},
        ]
    )
    assert data.inputs.severity_scored.tolist() == [True, False, False]
    assert data.inputs.true_severity[0] == 2


@pytest.mark.parametrize("value", [-1, 4])
def test_a_severity_outside_the_scale_is_rejected(value: int) -> None:
    parse_error([{Column.PRED_SEVERITY: value}], "severities outside")


def test_a_non_integer_severity_column_is_rejected() -> None:
    frame = prediction_frame([{}]).with_columns(pl.lit("high").alias(Column.GOLD_SEVERITY))
    with pytest.raises(InvalidFrameError, match="not an integer"):
        parse_frame(frame)


def test_citation_is_scored_where_there_is_a_gold_rule_and_a_missing_prediction_is_wrong() -> None:
    data = parsed(
        [
            {Column.GOLD_RULE: "a", Column.PRED_RULE: "a"},
            {Column.GOLD_RULE: "a", Column.PRED_RULE: "b"},
            {Column.GOLD_RULE: "a", Column.PRED_RULE: None},
            {Column.GOLD_RULE: None, Column.PRED_RULE: "a"},
        ]
    )
    assert data.inputs.citation_scored.tolist() == [True, True, True, False]
    assert data.inputs.citation_correct.tolist() == [True, False, False, False]


def probability_row(*values: float | None, pred: str = "V0") -> dict[Column | str, object]:
    columns = (
        Column.PROBABILITY_V0,
        Column.PROBABILITY_V1,
        Column.PROBABILITY_V2,
        Column.PROBABILITY_V3,
    )
    return {**dict(zip(columns, values, strict=True)), Column.PRED_VERDICT: pred}


def test_probabilities_are_scored_only_where_all_four_are_given() -> None:
    data = parsed(
        [
            probability_row(0.1, 0.2, 0.3, 0.4, pred="V3"),
            probability_row(None, None, None, None),
        ]
    )
    assert data.inputs.probability_scored.tolist() == [True, False]
    assert data.inputs.probabilities[0].tolist() == [0.1, 0.2, 0.3, 0.4]


@pytest.mark.parametrize(
    ("row", "fragment"),
    [
        (probability_row(0.5, None, 0.25, 0.25), "set in part"),
        (probability_row(0.5, 0.5, 0.5, 0.5), "sum to 1 in 1 rows"),
        (probability_row(1.5, -0.5, 0.0, 0.0), "sum to 1 in 1 rows"),
        (probability_row(float("nan"), 0.5, 0.25, 0.25), "NaN in 1 rows"),
    ],
)
def test_partial_nan_or_invalid_probabilities_are_rejected_by_row_count(
    row: dict[Column | str, object], fragment: str
) -> None:
    with pytest.raises(InvalidFrameError, match=fragment) as raised:
        parse_frame(prediction_frame([row]))
    assert "0.25" not in str(raised.value)


def test_nan_on_an_unscored_row_is_not_possible_because_unscored_means_null() -> None:
    data = parsed([probability_row(None, None, None, None)])
    assert not data.inputs.probability_scored.any()
    assert (data.inputs.probabilities == 0.0).all()


def test_the_predicted_verdict_must_be_a_most_probable_verdict() -> None:
    with pytest.raises(InvalidFrameError, match=r"not the most probable verdict .* in 1 rows"):
        parse_frame(prediction_frame([probability_row(0.1, 0.6, 0.2, 0.1, pred="V0")]))


def test_a_tie_for_the_most_probable_verdict_accepts_either() -> None:
    rows = [
        probability_row(0.5, 0.5, 0.0, 0.0, pred="V0"),
        probability_row(0.5, 0.5, 0.0, 0.0, pred="V1"),
    ]
    assert parsed(rows).size == 2


def test_the_most_probable_check_skips_pairs_without_probabilities() -> None:
    assert parsed([{Column.PRED_VERDICT: "V3"}]).size == 1


def test_a_contrast_pair_is_two_pairs_and_one_unit_even_under_two_rulesets() -> None:
    rows = [
        {
            Column.CONTRAST_PAIR_ID: "c1",
            Column.RULESET_ID: "strict",
            Column.GOLD_VERDICT: "V2",
            Column.PRED_VERDICT: "V2",
        },
        {
            Column.CONTRAST_PAIR_ID: "c1",
            Column.RULESET_ID: "lenient",
            Column.GOLD_VERDICT: "V0",
            Column.PRED_VERDICT: "V0",
        },
        {
            Column.CONTRAST_PAIR_ID: "c2",
            Column.RULESET_ID: "strict",
            Column.GOLD_VERDICT: "V2",
            Column.PRED_VERDICT: "V1",
        },
        {
            Column.CONTRAST_PAIR_ID: "c2",
            Column.RULESET_ID: "lenient",
            Column.GOLD_VERDICT: "V0",
            Column.PRED_VERDICT: "V0",
        },
        {},
    ]
    data = parsed(rows)
    assert data.inputs.contrast_member.tolist() == [True, True, True, True, False]
    assert data.inputs.contrast_solved.tolist() == [True, True, False, False, False]
    assert len(set(data.unit_codes.tolist())) == 3
    assert data.unit_codes[0] == data.unit_codes[1] != data.unit_codes[2]
    assert data.ruleset_codes[0] != data.ruleset_codes[1]


@pytest.mark.parametrize(
    "rows",
    [
        [{Column.CONTRAST_PAIR_ID: "c1"}],
        [{Column.CONTRAST_PAIR_ID: "c1"}] * 3,
    ],
)
def test_a_contrast_pair_that_is_not_two_pairs_is_rejected(rows: list[dict[str, Any]]) -> None:
    parse_error(rows, "contrast pair")


def test_the_fairness_groups_are_coded_and_slice_attributes_keep_nulls() -> None:
    data = parsed(
        [
            {Column.IDENTITY_GROUP: "identity_mention", Column.DIALECT: "aae"},
            {Column.IDENTITY_GROUP: "neutral", Column.DIALECT: "sae"},
            {},
        ]
    )
    assert data.inputs.identity_group.tolist() == [1, 0, -1]
    assert data.inputs.dialect_group.tolist() == [1, 0, -1]
    assert data.attributes[Column.IDENTITY_GROUP].tolist() == ["identity_mention", "neutral", None]


def test_a_frame_with_extra_columns_is_accepted() -> None:
    frame = prediction_frame(verdict_rows(["V0"], ["V1"])).with_columns(pl.lit("x").alias("note"))
    assert parse_frame(frame).size == 1
