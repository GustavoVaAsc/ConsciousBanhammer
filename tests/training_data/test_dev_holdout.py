import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

from banhammer.training_data import LeftOutReason, TrainingDataBuildError
from banhammer.training_data.dev_holdout import DevHoldOut
from training_data_scenario import message_id, pair_id, pairs_frame

PARENT_PAIR = pair_id("alpha", 1, 0)
REPLY = message_id(1, 1)
PAIRS = pairs_frame()
EVERY_PAIR = sorted(PAIRS["pair_id"].unique())


def split(dev: set[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
    return DevHoldOut(PAIRS, frozenset(dev)).split(PAIRS)


def reasons(held: pl.DataFrame) -> dict[str, int]:
    return dict(held.group_by("reason").len().iter_rows())


def test_a_dev_message_loses_its_training_rows_in_every_ruleset_and_keeps_its_test_rows() -> None:
    trainable, held = split({pair_id("alpha", 1, 1)})
    on_message = trainable.filter(pl.col("message_id") == REPLY)
    assert set(on_message["role"]) == {"test"}
    assert reasons(held) == {LeftOutReason.DEV_MESSAGE.value: 4}
    assert trainable.height + held.height == PAIRS.height


def test_a_training_row_that_replies_to_a_dev_message_is_held_out_as_a_dev_parent() -> None:
    trainable, held = split({PARENT_PAIR})
    replies = trainable.filter(pl.col("parent_message_id") == message_id(1, 0))
    assert set(replies["role"]) == {"test"}
    assert LeftOutReason.DEV_PARENT.value in reasons(held)
    assert LeftOutReason.DEV_MESSAGE.value in reasons(held)


def test_the_own_message_wins_over_the_parent_so_a_row_is_counted_once() -> None:
    both = {pair_id("alpha", 1, 0), pair_id("alpha", 1, 1)}
    trainable, held = split(both)
    assert held["pair_id"].len() == held.height
    assert trainable.height + held.height == PAIRS.height
    assert held.filter(pl.col("reason") == LeftOutReason.DEV_PARENT.value).height == 0


def test_the_test_rows_that_reply_to_a_dev_message_stay() -> None:
    trainable, _ = split({PARENT_PAIR})
    kept = trainable.filter(
        (pl.col("parent_message_id") == message_id(1, 0)) & (pl.col("role") == "test")
    )
    assert kept.height == 3


def test_no_dev_pair_leaves_every_row() -> None:
    trainable, held = split(set())
    assert trainable.equals(PAIRS)
    assert held.height == 0


def test_the_trainable_rows_keep_the_order_and_the_columns_of_the_input() -> None:
    trainable, _ = split({PARENT_PAIR})
    assert trainable.columns == PAIRS.columns
    assert trainable.equals(
        PAIRS.join(
            trainable.select("pair_id", "fold"),
            on=["pair_id", "fold"],
            how="semi",
            maintain_order="left",
        )
    )


def test_a_dev_pair_that_is_not_in_the_pool_stops_the_build_with_a_count() -> None:
    with pytest.raises(TrainingDataBuildError, match="1 pair"):
        DevHoldOut(PAIRS, frozenset({"alpha|discord:0000000000000000:99"}))


@given(st.sets(st.sampled_from(EVERY_PAIR), max_size=len(EVERY_PAIR)))
def test_no_dev_message_is_in_any_training_row_or_training_parent(dev: set[str]) -> None:
    trainable, held = split(dev)
    dev_messages = set(PAIRS.filter(pl.col("pair_id").is_in(sorted(dev)))["message_id"])
    train = trainable.filter(pl.col("role") == "train")
    assert not dev_messages & set(train["message_id"])
    assert not dev_messages & set(train["parent_message_id"].drop_nulls())
    assert trainable.height + held.height == PAIRS.height
