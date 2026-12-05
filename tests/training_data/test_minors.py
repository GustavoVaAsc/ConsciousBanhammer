import pytest

from banhammer.training_data import LeftOutReason
from training_data_scenario import (
    PARENT_TEXT,
    FlagByText,
    build_inputs,
    make_builder,
    message_id,
    pair_id,
)

FLAGGED_TEXT = f"<text of {message_id(1, 1)}>"
PAIR_ROWS = 3


def test_a_pair_whose_message_the_guard_flags_is_left_out_of_every_fold() -> None:
    built = make_builder(guard=FlagByText(FLAGGED_TEXT)).build(build_inputs())
    left = built.report.left_out[LeftOutReason.MINOR_EXCLUDED.value]
    assert (left.pairs, left.rows) == (3, 7)
    assert {item.pair_id for item in built.data.examples}.isdisjoint(
        {pair_id(ruleset, 1, 1) for ruleset in ("alpha", "beta", "gamma")}
    )


def test_a_pair_whose_parent_the_guard_flags_is_left_out_as_train_and_as_test_rows() -> None:
    built = make_builder(guard=FlagByText(PARENT_TEXT)).build(build_inputs())
    left = built.report.left_out[LeftOutReason.MINOR_EXCLUDED.value]
    assert left.pairs == 9
    roles = {item.role.value for item in built.data.examples}
    assert roles == {"train", "test"}
    assert all(item.attributes.channel_id for item in built.data.examples)


def test_the_screened_rows_are_not_counted_as_unlabelled_in_the_fraction() -> None:
    built = make_builder(guard=FlagByText(PARENT_TEXT)).build(build_inputs())
    assert built.report.unlabelled_fraction == 0


def test_nothing_is_left_out_when_the_guard_flags_nothing() -> None:
    built = make_builder().build(build_inputs())
    assert LeftOutReason.MINOR_EXCLUDED.value not in built.report.left_out


@pytest.mark.parametrize("flagged", [FLAGGED_TEXT, PARENT_TEXT])
def test_the_report_holds_no_flagged_text(flagged: str) -> None:
    built = make_builder(guard=FlagByText(flagged)).build(build_inputs())
    assert flagged not in built.report.model_dump_json()
