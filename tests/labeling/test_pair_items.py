import polars as pl
import pytest

from banhammer.labeling import (
    Stage1InputError,
    unique_pairs,
    with_message_text,
    with_stripped_commands,
)
from stage1_double import messages_frame, pairs_frame

PAIRS = pairs_frame(
    [
        {"pair_id": "beta|m3", "fold": 2, "language": "es"},
        {"pair_id": "alpha|m2", "fold": 3},
        {"pair_id": "alpha|m1", "fold": 2, "parent_text": "<parent>"},
        {"pair_id": "alpha|m1", "fold": 1, "parent_text": "<parent>"},
        {"pair_id": "alpha|m1", "fold": 3, "parent_text": "<parent>"},
    ]
)


def test_a_pair_has_one_row_whatever_the_number_of_folds_and_rows_are_in_ruleset_order() -> None:
    unique = unique_pairs(PAIRS)
    assert unique["pair_id"].to_list() == ["alpha|m1", "alpha|m2", "beta|m3"]
    assert unique["fold"].to_list() == [1, 3, 2]


def test_the_text_of_each_message_is_joined_by_message_id() -> None:
    items = with_message_text(
        unique_pairs(PAIRS),
        messages_frame({"m1": "<one>", "m2": "<two>", "m3": "<three>", "m9": "x"}),
    )
    assert items["text"].to_list() == ["<one>", "<two>", "<three>"]
    assert items["parent_text"].to_list() == ["<parent>", None, None]
    assert items["language"].to_list() == ["en", "en", "es"]


def test_a_pair_whose_message_is_missing_is_an_error_that_counts_and_never_quotes() -> None:
    with pytest.raises(Stage1InputError, match="2 pair") as error:
        with_message_text(unique_pairs(PAIRS), messages_frame({"m1": "<one>"}))
    assert "m2" not in str(error.value)


def test_a_missing_column_is_named() -> None:
    with pytest.raises(Stage1InputError, match="parent_text"):
        with_message_text(unique_pairs(PAIRS).drop("parent_text"), messages_frame({"m1": "x"}))


def test_a_kept_command_is_read_without_its_invocation_and_the_rest_is_untouched() -> None:
    messages = messages_frame({"m1": ".t <one>", "m2": "<two>", "m3": "<three>"})
    texts = pl.DataFrame({"message_id": ["m1"], "text": ["<one>"], "invocation": [".t"]})
    result = with_stripped_commands(messages, texts)
    assert result["text"].to_list() == ["<one>", "<two>", "<three>"]
    assert result["invocation"].to_list() == [".t", None, None]
    assert result["message_id"].to_list() == ["m1", "m2", "m3"]
    assert result.columns == [*messages.columns, "invocation"]


def test_a_stripped_text_for_a_message_that_is_not_there_is_an_error_with_a_count_only() -> None:
    messages = messages_frame({"m1": "<one>"})
    texts = pl.DataFrame(
        {"message_id": ["m1", "m8", "m9"], "text": ["<a>", "<b>", "<c>"], "invocation": [".t"] * 3}
    )
    with pytest.raises(Stage1InputError, match=r"^2 stripped text\(s\) name a message") as raised:
        with_stripped_commands(messages, texts)
    assert "m8" not in str(raised.value)


def test_the_invocation_travels_with_the_text_of_a_pair_item() -> None:
    messages = with_stripped_commands(
        messages_frame({"m1": ".t <one>", "m2": "<two>", "m3": "<three>"}),
        pl.DataFrame({"message_id": ["m1"], "text": ["<one>"], "invocation": [".t"]}),
    )
    items = with_message_text(unique_pairs(PAIRS), messages)
    assert items["text"].to_list() == ["<one>", "<two>", "<three>"]
    assert items["invocation"].to_list() == [".t", None, None]
