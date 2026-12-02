import polars as pl
import pytest

from banhammer.pairing import ExclusionCoverageError, MessageExclusions

LABELS = {"a": "command_only", "b": "command_with_content", "c": "not_command", "d": None}


def test_only_the_messages_with_the_excluded_label_are_excluded() -> None:
    exclusions = MessageExclusions.from_labels(LABELS, "command_only")
    assert exclusions.excluded_ids == {"a"}
    assert exclusions.judged_ids == {"a", "b", "c", "d"}


def test_an_unknown_label_is_never_excluded() -> None:
    exclusions = MessageExclusions.from_labels({"d": None}, "command_only")
    assert exclusions.excluded_ids == frozenset()
    assert exclusions.judged_ids == {"d"}


def test_the_expression_is_true_for_the_excluded_rows_only() -> None:
    exclusions = MessageExclusions.from_labels(LABELS, "command_only")
    frame = pl.DataFrame({"message_id": ["a", "b", "d", "zzz"]})
    flags = frame.select(exclusions.is_excluded().alias("out"))["out"].to_list()
    assert flags == [True, False, False, False]


def test_the_expression_with_nothing_excluded_is_false_everywhere() -> None:
    exclusions = MessageExclusions(frozenset({"a"}), frozenset())
    frame = pl.DataFrame({"message_id": ["a", "b"]})
    assert frame.select(exclusions.is_excluded().alias("out"))["out"].to_list() == [False, False]


def test_flags_that_name_exactly_the_pool_cover_it() -> None:
    MessageExclusions.from_labels(LABELS, "command_only").require_covering(["d", "c", "b", "a"])


def test_a_pool_message_without_a_flag_is_an_error() -> None:
    exclusions = MessageExclusions.from_labels(LABELS, "command_only")
    with pytest.raises(ExclusionCoverageError, match=r"1 pool message\(s\) without.*e$"):
        exclusions.require_covering(["a", "b", "c", "d", "e"])


def test_a_flag_for_a_message_outside_the_pool_is_an_error() -> None:
    exclusions = MessageExclusions.from_labels(LABELS, "command_only")
    with pytest.raises(ExclusionCoverageError, match=r"1 command flag\(s\) for messages absent"):
        exclusions.require_covering(["a", "b", "c"])


def test_both_gaps_are_reported_together() -> None:
    exclusions = MessageExclusions.from_labels({"a": None, "x": None}, "command_only")
    with pytest.raises(ExclusionCoverageError) as raised:
        exclusions.require_covering(["a", "y"])
    assert "without a command flag" in str(raised.value)
    assert "absent from the pool" in str(raised.value)
