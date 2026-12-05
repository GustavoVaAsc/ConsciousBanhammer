import numpy as np
import pytest

from banhammer.core.constants import SYNTHETIC_CHANNEL_ID
from banhammer.models.constants import ExampleRole
from banhammer.models.errors import InnerSplitError
from banhammer.models.inner_split import InnerSplitter
from banhammer.models.settings import ValidationSplitSettings
from banhammer.models.training_records import TrainingExample
from models_training import example


def grid(rulesets: int = 6, channels: int = 8) -> list[TrainingExample]:
    return [
        example(f"r{ruleset}-c{channel}", f"r{ruleset}", 1, ExampleRole.TRAIN, f"c{channel}")
        for ruleset in range(rulesets)
        for channel in range(channels)
    ]


def splitter(
    seed: int = 0, ruleset_share: float = 0.34, channel_share: float = 0.25
) -> InnerSplitter:
    settings = ValidationSplitSettings(ruleset_share=ruleset_share, channel_share=channel_share)
    return InnerSplitter(settings, np.random.default_rng(seed))


def test_no_ruleset_and_no_channel_is_on_both_sides() -> None:
    result = splitter().split(grid())
    assert result.train
    assert result.validation
    assert not {item.ruleset_id for item in result.train} & {
        item.ruleset_id for item in result.validation
    }
    assert not {item.attributes.channel_id for item in result.train} & {
        item.attributes.channel_id for item in result.validation
    }


def test_the_rows_of_mixed_ruleset_and_channel_are_dropped_and_counted() -> None:
    examples = grid(rulesets=6, channels=8)
    result = splitter().split(examples)
    assert len(result.train) + len(result.validation) + result.dropped == len(examples)
    assert result.dropped > 0
    assert len({item.ruleset_id for item in result.validation}) == 2
    assert len({item.attributes.channel_id for item in result.validation}) == 2


def test_the_same_seed_gives_the_same_split_and_another_seed_another_one() -> None:
    first = splitter(seed=1).split(grid())
    assert splitter(seed=1).split(grid()) == first
    assert any(splitter(seed=other).split(grid()) != first for other in range(2, 8))


def test_a_ruleset_or_channel_share_sets_aside_at_least_one_and_keeps_at_least_one() -> None:
    result = splitter(ruleset_share=0.01, channel_share=0.99).split(grid(rulesets=3, channels=3))
    assert len({item.ruleset_id for item in result.validation}) == 1
    assert len({item.attributes.channel_id for item in result.train}) >= 1


def test_one_ruleset_or_one_channel_cannot_be_split() -> None:
    with pytest.raises(InnerSplitError, match="ruleset"):
        splitter().split(grid(rulesets=1))
    with pytest.raises(InnerSplitError, match="channel"):
        splitter().split(grid(channels=1))


def test_a_split_that_leaves_no_validation_rows_is_an_error() -> None:
    sparse = [
        example("a", "r0", 1, ExampleRole.TRAIN, "c0"),
        example("b", "r1", 1, ExampleRole.TRAIN, "c1"),
    ]
    failures = 0
    for seed in range(20):
        try:
            result = splitter(seed=seed, ruleset_share=0.5, channel_share=0.5).split(sparse)
        except InnerSplitError as error:
            assert "validation" in str(error)
            failures += 1
        else:
            assert len(result.validation) == 1
    assert 0 < failures < 20


def synthetic_rows(rulesets: int = 6) -> list[TrainingExample]:
    return [
        example(f"r{ruleset}-synthetic", f"r{ruleset}", 1, ExampleRole.TRAIN, SYNTHETIC_CHANNEL_ID)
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


def test_the_synthetic_channel_is_not_a_channel_to_set_aside_or_to_count() -> None:
    with pytest.raises(InnerSplitError, match="channel"):
        splitter().split([*grid(rulesets=3, channels=1), *synthetic_rows(3)])
