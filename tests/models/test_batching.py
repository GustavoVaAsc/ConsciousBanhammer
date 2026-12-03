import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from banhammer.core.constants import Verdict
from banhammer.models.batching import LengthGroupedBatcher, PaddingCollator
from banhammer.models.errors import InvalidBatchError
from banhammer.models.records import EncodedMessage, MessageLabels
from banhammer.models.settings import BatchingSettings

PAD = 1


def batcher(max_rows: int, chunk_factor: int = 2) -> LengthGroupedBatcher:
    return LengthGroupedBatcher(BatchingSettings(max_rows=max_rows, chunk_factor=chunk_factor))


def message(*lengths: int, labelled: bool = False) -> EncodedMessage:
    item_ids = tuple(tuple(range(10, 10 + length)) for length in lengths)
    labels = (
        MessageLabels(
            violations=tuple(index == 0 for index in range(len(lengths))),
            severities=tuple(2 if index == 0 else 0 for index in range(len(lengths))),
            verdict=Verdict.V2,
        )
        if labelled
        else None
    )
    return EncodedMessage(item_ids=item_ids, labels=labels)


def test_the_collator_pads_to_the_longest_item_of_the_batch() -> None:
    batch = PaddingCollator(PAD).collate([message(3, 5), message(2)])
    assert batch.input_ids.shape == (3, 5)
    assert batch.input_ids[2].tolist() == [10, 11, PAD, PAD, PAD]
    assert batch.attention_mask.tolist() == [
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1],
        [1, 1, 0, 0, 0],
    ]


def test_the_collator_records_which_message_and_slot_each_row_belongs_to() -> None:
    batch = PaddingCollator(PAD).collate([message(3, 5), message(2), message(1, 1, 1)])
    assert batch.message_index.tolist() == [0, 0, 1, 2, 2, 2]
    assert batch.item_slot.tolist() == [0, 1, 0, 0, 1, 2]
    assert batch.message_count == 3
    assert batch.max_items == 3
    assert batch.targets is None


def test_the_collator_builds_targets_from_the_labels() -> None:
    batch = PaddingCollator(PAD).collate([message(3, 4, labelled=True), message(2, labelled=True)])
    assert batch.targets is not None
    assert batch.targets.violations.tolist() == [1.0, 0.0, 1.0]
    assert batch.targets.severities.tolist() == [2, 0, 2]
    assert batch.targets.verdicts.tolist() == [Verdict.V2.ordinal, Verdict.V2.ordinal]


def test_a_batch_that_mixes_labelled_and_unlabelled_messages_is_rejected() -> None:
    with pytest.raises(InvalidBatchError, match="labels"):
        PaddingCollator(PAD).collate([message(3, labelled=True), message(3)])


def test_an_empty_batch_is_rejected() -> None:
    with pytest.raises(InvalidBatchError, match="empty"):
        PaddingCollator(PAD).collate([])


def test_the_batch_moves_to_a_device_and_keeps_its_layout() -> None:
    batch = PaddingCollator(PAD).collate([message(3, labelled=True)]).to(torch.device("cpu"))
    assert batch.input_ids.device.type == "cpu"
    assert batch.targets is not None
    assert batch.message_count == 1


def test_messages_of_similar_length_share_a_batch_and_their_items_stay_together() -> None:
    messages = [message(50, 50), message(5, 5), message(48, 52), message(6, 4)]
    batches = batcher(4).batches(messages)
    assert sorted(map(sorted, batches)) == [[0, 2], [1, 3]]


def test_a_message_with_more_items_than_the_row_limit_gets_a_batch_of_its_own() -> None:
    batches = batcher(2).batches([message(3, 3, 3), message(2)])
    assert sorted(map(sorted, batches)) == [[0], [1]]


def test_the_batcher_without_a_generator_is_deterministic_and_longest_first() -> None:
    messages = [message(5), message(9), message(7)]
    grouped = batcher(1)
    assert grouped.batches(messages) == [[1], [2], [0]]
    assert grouped.batches(messages) == grouped.batches(messages)


def test_a_generator_shuffles_the_batch_order_and_the_same_seed_repeats_it() -> None:
    messages = [message(length) for length in range(1, 21)]
    grouped = batcher(1)
    first = grouped.batches(messages, np.random.default_rng(0))
    again = grouped.batches(messages, np.random.default_rng(0))
    assert first == again
    assert first != grouped.batches(messages)
    assert sorted(index for batch in first for index in batch) == list(range(20))


@settings(max_examples=60, deadline=None)
@given(
    items=st.lists(st.lists(st.integers(1, 30), min_size=1, max_size=4), min_size=1, max_size=15),
    max_rows=st.integers(1, 8),
    seed=st.integers(0, 10),
)
def test_property_every_message_is_in_exactly_one_batch_within_the_row_limit(
    items: list[list[int]], max_rows: int, seed: int
) -> None:
    messages = [message(*lengths) for lengths in items]
    batches = batcher(max_rows).batches(messages, np.random.default_rng(seed))
    assert sorted(index for batch in batches for index in batch) == list(range(len(messages)))
    for batch in batches:
        rows = sum(len(messages[index].item_ids) for index in batch)
        assert rows <= max_rows or len(batch) == 1


def test_ties_in_length_keep_their_order_in_the_descending_sort() -> None:
    messages = [message(5), message(5), message(9), message(5)]
    assert batcher(1).batches(messages) == [[2], [0], [1], [3]]


def test_the_composition_of_the_batches_varies_with_the_seed() -> None:
    messages = [message(length % 17 + 1) for length in range(80)]
    grouped = batcher(4, chunk_factor=5)

    def composition(seed: int) -> set[frozenset[int]]:
        return {
            frozenset(batch) for batch in grouped.batches(messages, np.random.default_rng(seed))
        }

    assert composition(0) != composition(1)
    assert composition(0) == composition(0)


def test_the_batches_of_a_chunk_hold_only_messages_of_that_chunk() -> None:
    messages = [message(length) for length in range(1, 41)]
    grouped = batcher(2, chunk_factor=2)
    batches = grouped.batches(messages, np.random.default_rng(3))
    assert all(len(batch) <= 2 for batch in batches)
    assert sorted(index for batch in batches for index in batch) == list(range(40))
