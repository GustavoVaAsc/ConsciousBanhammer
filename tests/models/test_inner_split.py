import numpy as np
import pytest

from banhammer.core.constants import SYNTHETIC_CHANNEL_ID
from banhammer.models.constants import ExampleRole
from banhammer.models.errors import InnerSplitError
from banhammer.models.inner_split import InnerSplitter
from banhammer.models.settings import ValidationSplitSettings
from banhammer.models.training_records import TrainingExample
from models_tiny import sentence
from models_training import example

SHARED_EVERY = 4


def message_words(index: int) -> tuple[int, ...]:
    return (index + 1, index + 2)


def grid(rulesets: int = 6, messages: int = 8) -> list[TrainingExample]:
    """One row per ruleset and message; every `SHARED_EVERY`-th message is in every ruleset."""
    rows = []
    for ruleset in range(rulesets):
        for index in range(messages):
            shared = index % SHARED_EVERY == 0
            key = index if shared else index + ruleset * messages
            rows.append(
                example(
                    f"r{ruleset}-m{key}",
                    f"r{ruleset}",
                    1,
                    ExampleRole.TRAIN,
                    f"c{index % 3}",
                    words=message_words(key % 100),
                )
            )
    return rows


def splitter(seed: int = 0, ruleset_share: float = 0.34) -> InnerSplitter:
    settings = ValidationSplitSettings(ruleset_share=ruleset_share)
    return InnerSplitter(settings, np.random.default_rng(seed))


def message_key(item: TrainingExample) -> tuple[str, str | None]:
    return (item.message.text, item.message.parent)


def test_validation_is_exactly_the_rows_of_the_drawn_rulesets() -> None:
    examples = grid()
    result = splitter().split(examples)
    drawn = {item.ruleset_id for item in result.validation}
    assert len(drawn) == 2
    assert set(result.validation) == {item for item in examples if item.ruleset_id in drawn}
    assert not drawn & {item.ruleset_id for item in result.train}


def test_no_message_is_in_both_training_and_validation() -> None:
    result = splitter().split(grid())
    assert result.train
    assert not {message_key(item) for item in result.train} & {
        message_key(item) for item in result.validation
    }


def test_training_rows_that_share_a_validation_message_are_dropped_and_counted() -> None:
    examples = grid()
    result = splitter().split(examples)
    validating = {message_key(item) for item in result.validation}
    expected = [
        item
        for item in examples
        if item not in set(result.validation) and message_key(item) in validating
    ]
    assert result.dropped == len(expected) > 0
    assert len(result.train) + len(result.validation) + result.dropped == len(examples)


def test_a_channel_may_be_on_both_sides() -> None:
    result = splitter().split(grid())
    assert {item.attributes.channel_id for item in result.train} & {
        item.attributes.channel_id for item in result.validation
    }


def test_the_same_seed_gives_the_same_split_and_another_seed_another_one() -> None:
    first = splitter(seed=1).split(grid())
    assert splitter(seed=1).split(grid()) == first
    assert any(splitter(seed=other).split(grid()) != first for other in range(2, 8))


def test_a_ruleset_share_sets_aside_at_least_one_and_keeps_at_least_one() -> None:
    low = splitter(ruleset_share=0.01).split(grid(rulesets=3))
    assert len({item.ruleset_id for item in low.validation}) == 1
    high = splitter(ruleset_share=0.99).split(grid(rulesets=3))
    assert len({item.ruleset_id for item in high.train}) == 1


def test_one_ruleset_cannot_be_split() -> None:
    with pytest.raises(InnerSplitError, match="ruleset"):
        splitter().split(grid(rulesets=1))


def test_a_split_that_leaves_no_training_rows_is_an_error() -> None:
    same_message = [
        example("a", "r0", 1, ExampleRole.TRAIN, "c0"),
        example("b", "r1", 1, ExampleRole.TRAIN, "c1"),
    ]
    with pytest.raises(InnerSplitError, match="training"):
        splitter(ruleset_share=0.5).split(same_message)


def synthetic_rows(rulesets: int = 6) -> list[TrainingExample]:
    return [
        example(
            f"r{ruleset}-synthetic",
            f"r{ruleset}",
            1,
            ExampleRole.TRAIN,
            SYNTHETIC_CHANNEL_ID,
            words=(110 + ruleset,),
        )
        for ruleset in range(rulesets)
    ]


def test_synthetic_rows_train_unless_their_ruleset_is_set_aside_and_then_are_dropped() -> None:
    extras = synthetic_rows()
    result = splitter().split([*grid(), *extras])
    validating = {item.ruleset_id for item in result.validation}
    assert {item.ruleset_id for item in extras if item in result.train} == (
        {item.ruleset_id for item in extras} - validating
    )
    assert not set(extras) & set(result.validation)
    assert result.dropped_synthetic == len(validating)
    assert not {item for item in extras if item.ruleset_id in validating} & set(result.train)
    assert SYNTHETIC_CHANNEL_ID not in {item.attributes.channel_id for item in result.validation}


def test_no_validation_ruleset_has_a_synthetic_training_row() -> None:
    for seed in range(8):
        result = splitter(seed=seed).split([*grid(), *synthetic_rows()])
        validating = {item.ruleset_id for item in result.validation}
        synthetic_training = {
            item.ruleset_id
            for item in result.train
            if item.attributes.channel_id == SYNTHETIC_CHANNEL_ID
        }
        assert not validating & synthetic_training


def test_the_two_kinds_of_dropped_rows_are_counted_apart_and_add_up() -> None:
    examples = [*grid(), *synthetic_rows()]
    result = splitter().split(examples)
    assert result.dropped_synthetic > 0
    assert len(result.train) + len(result.validation) + result.dropped + (
        result.dropped_synthetic
    ) == len(examples)
    plain = splitter().split(grid())
    assert result.dropped == plain.dropped


def test_the_synthetic_rows_do_not_change_the_split_of_the_other_rows() -> None:
    plain = splitter(seed=3).split(grid())
    with_extras = splitter(seed=3).split([*grid(), *synthetic_rows()])
    assert with_extras.validation == plain.validation
    assert with_extras.dropped == plain.dropped
    assert [
        item for item in with_extras.train if item.attributes.channel_id != "synthetic"
    ] == list(plain.train)


def test_a_synthetic_row_with_a_validation_message_text_is_dropped_as_an_overlap() -> None:
    drawn = splitter().split(grid())
    training_ruleset = drawn.train[0].ruleset_id
    twin = drawn.validation[0].model_copy(
        update={
            "pair_id": "twin",
            "ruleset_id": training_ruleset,
            "attributes": example(channel_id=SYNTHETIC_CHANNEL_ID).attributes,
        }
    )
    examples = [*grid(), twin]
    result = splitter().split(examples)
    assert {item.ruleset_id for item in result.validation} == {
        item.ruleset_id for item in drawn.validation
    }
    assert twin not in result.train
    assert result.dropped >= drawn.dropped + 1
    assert len(result.train) + len(result.validation) + result.dropped + (
        result.dropped_synthetic
    ) == len(examples)


def two_ruleset_rows(second_parent: str | None) -> list[TrainingExample]:
    return [
        example("a", "r0", 1, ExampleRole.TRAIN, "c0", words=(1, 2)),
        example("b", "r1", 1, ExampleRole.TRAIN, "c1", words=(1, 2), parent=second_parent),
    ]


def test_the_same_text_under_another_parent_is_not_an_overlap() -> None:
    for seed in range(4):
        result = splitter(seed=seed, ruleset_share=0.5).split(two_ruleset_rows(sentence(7)))
        assert result.dropped == 0
        assert len(result.train) == len(result.validation) == 1


def test_the_same_text_under_the_same_parent_is_an_overlap() -> None:
    for seed in range(4):
        with pytest.raises(InnerSplitError, match="training"):
            splitter(seed=seed, ruleset_share=0.5).split(two_ruleset_rows(None))


def test_a_split_that_leaves_no_validation_rows_is_an_error() -> None:
    only_synthetic = [
        example("a", "r0", 1, ExampleRole.TRAIN, SYNTHETIC_CHANNEL_ID, words=(1,)),
        example("b", "r1", 1, ExampleRole.TRAIN, SYNTHETIC_CHANNEL_ID, words=(2,)),
    ]
    with pytest.raises(InnerSplitError, match="validation"):
        splitter(ruleset_share=0.5).split(only_synthetic)
