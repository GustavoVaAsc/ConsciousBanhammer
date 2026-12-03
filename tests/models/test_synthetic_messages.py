import numpy as np
import pytest

from banhammer.models.errors import InputTooLongError
from banhammer.models.settings import LengthProfile
from banhammer.models.synthetic_messages import SyntheticMessages, TokenSpace
from models_tiny import benchmark_settings

START = 5
END = 6
SPECIALS = frozenset({0, 1, 2, 3, START, END})
SPACE = TokenSpace(vocab_size=60, special_ids=SPECIALS, start_id=START, end_id=END)


def synthetic(
    profile: LengthProfile, max_length: int = 512, seed: int = 0, share: float = 0.3
) -> SyntheticMessages:
    return SyntheticMessages(
        benchmark_settings(profile, share), SPACE, max_length, np.random.default_rng(seed)
    )


def fixed_profile(message: int, parent: int, rule: int) -> LengthProfile:
    return LengthProfile(message=(message,), parent=(parent,), rule=(rule,))


def test_an_item_has_the_four_special_positions_and_the_three_segments() -> None:
    (message,) = synthetic(fixed_profile(10, 6, 7)).draw(1, 3)
    assert len(message.item_ids) == 3
    assert {len(item) for item in message.item_ids} == {4 + 10 + 6 + 7}
    for item in message.item_ids:
        assert item[0] == START
        assert item[-1] == END
        assert item[1 + 6 + 10 : 1 + 6 + 10 + 2] == (END, END)


def test_the_items_of_a_message_share_the_message_and_parent_but_not_the_rule() -> None:
    (message,) = synthetic(fixed_profile(10, 6, 7)).draw(1, 2)
    first, second = message.item_ids
    shared = 1 + 6 + 10
    assert first[:shared] == second[:shared]
    assert first[shared:] != second[shared:]


def test_content_ids_are_inside_the_vocabulary_and_never_special() -> None:
    messages = synthetic(fixed_profile(30, 20, 20)).draw(8, 4)
    for message in messages:
        for item in message.item_ids:
            content = [token for token in item if token not in (START, END)]
            assert len(content) == len(item) - 4
            assert not SPECIALS & set(content)
            assert max(item) < SPACE.vocab_size


def test_the_lengths_come_from_the_profile() -> None:
    profile = LengthProfile(message=(3, 9), parent=(0, 5), rule=(2, 4))
    lengths = {len(item) for message in synthetic(profile).draw(60, 1) for item in message.item_ids}
    assert lengths <= {4 + m + p + r for m in (3, 9) for p in (0, 5) for r in (2, 4)}
    assert len(lengths) > 3


def test_an_input_over_the_window_loses_the_parent_then_message_tokens_but_never_the_rule() -> None:
    (message,) = synthetic(fixed_profile(300, 100, 50), max_length=200).draw(1, 2)
    assert {len(item) for item in message.item_ids} == {200}
    assert all(len(item) <= 200 for item in message.item_ids)
    (tight,) = synthetic(fixed_profile(30, 100, 50), max_length=60).draw(1, 1)
    assert len(tight.item_ids[0]) == 60


def test_the_parent_and_rule_alone_over_the_window_are_clipped_or_refused() -> None:
    (message,) = synthetic(fixed_profile(5, 500, 10), max_length=64).draw(1, 1)
    assert len(message.item_ids[0]) <= 64
    with pytest.raises(InputTooLongError, match="rule"):
        synthetic(fixed_profile(5, 0, 100), max_length=64).draw(1, 1)


def test_the_violation_share_comes_from_the_settings() -> None:
    profile = fixed_profile(4, 0, 3)
    none = synthetic(profile, share=0.0).draw(5, 4)
    every = synthetic(profile, share=1.0).draw(5, 4)
    assert not any(any(m.labels.violations) for m in none if m.labels)
    assert all(all(m.labels.violations) for m in every if m.labels)


def test_the_same_seed_draws_the_same_messages_and_labels_are_valid() -> None:
    profile = LengthProfile(message=(3, 9), parent=(0, 5), rule=(2, 4))
    first = synthetic(profile, seed=3).draw(4, 3)
    assert first == synthetic(profile, seed=3).draw(4, 3)
    assert all(message.labels is not None for message in first)
