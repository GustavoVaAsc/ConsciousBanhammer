import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from banhammer.core.constants import Verdict
from banhammer.models.errors import InputTooLongError
from banhammer.models.input_builder import InputBuilder
from banhammer.models.records import MessageLabels, MessageText, RuleItem
from banhammer.models.settings import InputLayoutSettings
from models_tiny import (
    BOS_ID,
    EOS_ID,
    marker_ids,
    sentence,
    tiny_tokenizer,
    word_id,
)

CONTEXT = marker_ids("context", ":")
MESSAGE = marker_ids("message", ":")


def builder(max_length: int = 512, context_max_tokens: int = 128) -> InputBuilder:
    layout = InputLayoutSettings(max_length=max_length, context_max_tokens=context_max_tokens)
    return InputBuilder(tiny_tokenizer(), layout)


def ids(*indices: int) -> list[int]:
    return [word_id(index) for index in indices]


def rule(*indices: int) -> RuleItem:
    return RuleItem(text=sentence(*indices))


def test_the_layout_is_context_message_then_the_rule_after_the_pair_separator() -> None:
    encoded = builder().encode(
        MessageText(text=sentence(1, 2), parent=sentence(3, 4)), [rule(5), rule(6, 7)]
    )
    assert encoded.item_ids[0] == (
        BOS_ID,
        *CONTEXT,
        *ids(3, 4),
        *MESSAGE,
        *ids(1, 2),
        EOS_ID,
        EOS_ID,
        *ids(5),
        EOS_ID,
    )
    assert encoded.item_ids[1][-4:] == (EOS_ID, *ids(6, 7), EOS_ID)
    assert len(encoded.item_ids) == 2


def test_the_rule_item_carries_its_scope_and_exceptions() -> None:
    item = RuleItem(text=sentence(5), scope=sentence(6), exceptions=sentence(7))
    encoded = builder().encode(MessageText(text=sentence(1), parent=None), [item])
    scope = marker_ids("scope", ":")
    exceptions = marker_ids("exceptions", ":")
    expected = (*ids(5), *scope, *ids(6), *exceptions, *ids(7), EOS_ID)
    assert encoded.item_ids[0][-len(expected) :] == expected


def test_a_message_without_a_parent_has_no_context_segment() -> None:
    encoded = builder().encode(MessageText(text=sentence(1), parent=None), [rule(5)])
    assert encoded.item_ids[0] == (BOS_ID, *MESSAGE, *ids(1), EOS_ID, EOS_ID, *ids(5), EOS_ID)


def test_context_dropout_leaves_out_the_parent_on_request() -> None:
    message = MessageText(text=sentence(1), parent=sentence(3))
    dropped = builder().encode(message, [rule(5)], with_context=False)
    assert (
        dropped.item_ids
        == builder().encode(MessageText(text=sentence(1), parent=None), [rule(5)]).item_ids
    )


def test_the_parent_is_cut_from_its_start_to_the_context_limit() -> None:
    encoded = builder(context_max_tokens=3).encode(
        MessageText(text=sentence(1), parent=sentence(10, 11, 12, 13, 14)), [rule(5)]
    )
    assert encoded.item_ids[0][1 : 1 + 2 + 3] == (*CONTEXT, *ids(12, 13, 14))


def test_the_message_is_cut_from_its_end_when_the_pair_is_over_the_window() -> None:
    message = MessageText(text=sentence(*range(30)), parent=sentence(40, 41))
    encoded = builder(max_length=20).encode(message, [rule(5, 6)])
    assert encoded.item_ids[0] == (
        BOS_ID,
        *CONTEXT,
        *ids(40, 41),
        *MESSAGE,
        *ids(*range(8)),
        EOS_ID,
        EOS_ID,
        *ids(5, 6),
        EOS_ID,
    )


def test_the_parent_gives_way_when_the_message_would_keep_no_token() -> None:
    message = MessageText(text=sentence(1, 2, 3), parent=sentence(*range(40, 60)))
    encoded = builder(max_length=14).encode(message, [rule(5, 6)])
    assert encoded.item_ids[0] == (
        BOS_ID,
        *CONTEXT,
        *ids(57, 58, 59),
        *MESSAGE,
        *ids(1),
        EOS_ID,
        EOS_ID,
        *ids(5, 6),
        EOS_ID,
    )


def test_a_rule_item_that_leaves_no_room_for_the_message_is_an_error_never_cut() -> None:
    with pytest.raises(InputTooLongError, match="rule"):
        builder(max_length=8).encode(MessageText(text=sentence(1), parent=None), [rule(*range(10))])


def test_the_message_alone_has_no_markers_and_is_cut_from_its_end() -> None:
    flat = builder(max_length=6)
    assert flat.encode_message_alone(MessageText(text=sentence(1, 2), parent=sentence(9))) == (
        BOS_ID,
        *ids(1, 2),
        EOS_ID,
    )
    assert flat.encode_message_alone(MessageText(text=sentence(*range(20)), parent=None)) == (
        BOS_ID,
        *ids(0, 1, 2, 3),
        EOS_ID,
    )


def test_the_pad_token_id_is_the_tokenizers() -> None:
    assert builder().pad_token_id == 1


@settings(max_examples=60, deadline=None)
@given(
    message=st.lists(st.integers(0, 100), min_size=1, max_size=60),
    parent=st.lists(st.integers(0, 100), max_size=60),
    rule_text=st.lists(st.integers(0, 100), min_size=1, max_size=12),
    max_length=st.integers(26, 64),
    context_max_tokens=st.integers(1, 20),
)
def test_property_every_item_fits_the_window_and_keeps_its_rule_whole(
    message: list[int],
    parent: list[int],
    rule_text: list[int],
    max_length: int,
    context_max_tokens: int,
) -> None:
    encoded = builder(max_length, context_max_tokens).encode(
        MessageText(text=sentence(*message), parent=sentence(*parent) if parent else None),
        [rule(*rule_text), rule(5)],
    )
    for item, rule_ids in zip(encoded.item_ids, (ids(*rule_text), ids(5)), strict=True):
        assert len(item) <= max_length
        assert item[0] == BOS_ID
        assert item[-1 - len(rule_ids) : -1] == tuple(rule_ids)
        assert item[-2 - len(rule_ids)] == EOS_ID
        assert MESSAGE[0] in item


def labels(violations: tuple[bool, ...], severities: tuple[int, ...]) -> MessageLabels:
    return MessageLabels(violations=violations, severities=severities, verdict=Verdict.V2)


def test_the_flat_target_is_the_severity_of_the_primary_rule() -> None:
    item_labels = labels((False, True, True), (3, 1, 2))
    assert item_labels.primary_severity == 2
    flat = builder().encode_flat(MessageText(text=sentence(1, 2)), item_labels)
    assert flat.item_ids == (builder().encode_message_alone(MessageText(text=sentence(1, 2))),)
    assert flat.labels == labels((True,), (2,))


def test_a_message_that_breaks_no_rule_has_flat_severity_zero_whatever_the_items_say() -> None:
    item_labels = labels((False, False), (3, 2))
    assert item_labels.primary_severity == 0
    flat = builder().encode_flat(MessageText(text=sentence(1)), item_labels)
    assert flat.labels == labels((False,), (0,))


def test_the_flat_input_without_labels_has_none() -> None:
    assert builder().encode_flat(MessageText(text=sentence(1)), None).labels is None
