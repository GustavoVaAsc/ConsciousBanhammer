import polars as pl

from banhammer.labeling import stage2_trigger

THRESHOLD = 0.8
FLAGGED = frozenset({"r-flag"})


def labels(*rows: tuple[list[str] | None, str | None, float | None]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "rule_ids": [row[0] for row in rows],
            "verdict": [row[1] for row in rows],
            "confidence": [row[2] for row in rows],
        },
        schema={"rule_ids": pl.List(pl.String), "verdict": pl.String, "confidence": pl.Float64},
    )


def test_a_confident_pass_or_content_action_under_an_unflagged_rule_stays_in_stage_one() -> None:
    frame = labels(([], "V0", 0.99), (["r-1"], "V1", 0.95), (["r-1"], "V1", 0.8))
    assert stage2_trigger(frame, FLAGGED, THRESHOLD).to_list() == [False, False, False]


def test_a_confidence_below_the_threshold_triggers_and_the_threshold_itself_does_not() -> None:
    frame = labels(([], "V0", 0.79), (["r-1"], "V1", 0.7999), (["r-1"], "V1", 0.8))
    assert stage2_trigger(frame, FLAGGED, THRESHOLD).to_list() == [True, True, False]


def test_a_timeout_or_a_ban_triggers_whatever_the_confidence() -> None:
    frame = labels((["r-1"], "V2", 1.0), (["r-1"], "V3", 1.0))
    assert stage2_trigger(frame, FLAGGED, THRESHOLD).to_list() == [True, True]


def test_a_flagged_primary_rule_triggers_but_a_flagged_secondary_rule_does_not() -> None:
    frame = labels((["r-flag", "r-1"], "V1", 0.99), (["r-1", "r-flag"], "V1", 0.99))
    assert stage2_trigger(frame, FLAGGED, THRESHOLD).to_list() == [True, False]


def test_a_pair_without_a_usable_answer_goes_to_stage_two() -> None:
    frame = labels((None, None, None))
    assert stage2_trigger(frame, FLAGGED, THRESHOLD).to_list() == [True]


def test_the_result_is_a_boolean_series_named_for_the_column() -> None:
    result = stage2_trigger(labels(([], "V0", 0.9)), FLAGGED, THRESHOLD)
    assert (result.name, result.dtype) == ("needs_stage2", pl.Boolean)
    assert stage2_trigger(labels(), FLAGGED, THRESHOLD).len() == 0
