import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from banhammer.evaluation import AmbiguousUnitError, ClusterLayout

RULESETS = np.array([0] * 6 + [1] * 3 + [2] * 1)
PAIRS = np.arange(RULESETS.size)


def layout() -> ClusterLayout:
    return ClusterLayout([RULESETS], PAIRS)


def test_a_draw_holds_whole_numbers_of_rulesets_worth_of_pairs() -> None:
    rng = np.random.default_rng(0)
    sizes = np.bincount(RULESETS)
    for _ in range(200):
        drawn = layout().draw(rng)
        counts = np.bincount(RULESETS[drawn], minlength=3)
        assert (counts % sizes == 0).all()
        assert counts.sum() == drawn.size
        assert (counts // sizes).sum() == 3


def test_every_ruleset_is_drawn_with_replacement_so_some_draws_miss_and_repeat_one() -> None:
    rng = np.random.default_rng(1)
    shares = np.array([np.bincount(RULESETS[layout().draw(rng)], minlength=3) for _ in range(300)])
    assert (shares[:, 0] == 0).any()
    assert (shares[:, 0] >= 12).any()


def test_pairs_are_resampled_within_a_drawn_ruleset() -> None:
    rng = np.random.default_rng(2)
    seen_incomplete = False
    for _ in range(100):
        drawn = layout().draw(rng)
        biggest = drawn[RULESETS[drawn] == 0]
        if biggest.size == 6 and np.unique(biggest).size < 6:
            seen_incomplete = True
    assert seen_incomplete


def test_a_draw_is_the_same_for_the_same_generator_state() -> None:
    first = layout().draw(np.random.default_rng(5))
    second = layout().draw(np.random.default_rng(5))
    assert first.tolist() == second.tolist()
    assert first.tolist() != layout().draw(np.random.default_rng(6)).tolist()


def test_a_single_ruleset_is_always_drawn_and_its_pairs_are_resampled() -> None:
    single = ClusterLayout([np.zeros(5, dtype=np.intp)], np.arange(5))
    drawn = single.draw(np.random.default_rng(3))
    assert drawn.size == 5
    assert drawn.max() < 5


def test_a_unit_is_never_split() -> None:
    units = np.array([0, 0, 1, 2, 2, 3])
    rulesets = np.array([0, 0, 0, 1, 1, 1])
    layout = ClusterLayout([rulesets], units)
    rng = np.random.default_rng(4)
    for _ in range(200):
        taken = units[layout.draw(rng)]
        for unit in (0, 2):
            positions = np.flatnonzero(taken == unit).reshape(-1, 2)
            assert (positions[:, 1] - positions[:, 0] == 1).all()


@settings(max_examples=50)
@given(
    st.lists(st.integers(1, 5), min_size=1, max_size=6),
    st.integers(0, 2**31),
)
def test_a_draw_only_holds_indices_of_the_pairs_and_a_cluster_of_the_same_size(
    sizes: list[int], seed: int
) -> None:
    rulesets = np.repeat(np.arange(len(sizes)), sizes)
    drawn = ClusterLayout([rulesets], np.arange(rulesets.size)).draw(np.random.default_rng(seed))
    assert drawn.min() >= 0
    assert drawn.max() < rulesets.size
    counts = np.bincount(rulesets[drawn], minlength=len(sizes))
    assert (counts % np.array(sizes) == 0).all()


def test_a_channel_level_draws_whole_channels_inside_each_drawn_ruleset() -> None:
    rulesets = np.array([0] * 6 + [1] * 4)
    channels = np.array([0, 0, 0, 1, 1, 1, 0, 0, 2, 2])
    layout = ClusterLayout([rulesets, channels], np.arange(10))
    sizes = {(0, 0): 3, (0, 1): 3, (1, 0): 2, (1, 2): 2}
    rng = np.random.default_rng(0)
    both_draws_of_one_channel_in_one_ruleset = False
    for _ in range(300):
        drawn = layout.draw(rng)
        for (ruleset, channel), size in sizes.items():
            count = int(((rulesets[drawn] == ruleset) & (channels[drawn] == channel)).sum())
            assert count % size == 0
            both_draws_of_one_channel_in_one_ruleset |= count == 2 * size
    assert both_draws_of_one_channel_in_one_ruleset


def test_every_drawn_ruleset_keeps_its_own_size_under_the_channel_level() -> None:
    rulesets = np.array([0] * 6 + [1] * 4)
    channels = np.array([0, 0, 0, 1, 1, 1, 0, 0, 2, 2])
    layout = ClusterLayout([rulesets, channels], np.arange(10))
    rng = np.random.default_rng(1)
    for _ in range(200):
        drawn = layout.draw(rng)
        counts = np.bincount(rulesets[drawn], minlength=2)
        drawn_rulesets = counts // np.array([6, 4])
        assert drawn_rulesets.sum() == 2
        assert counts.sum() == drawn.size


def test_a_channel_code_can_repeat_across_rulesets_without_merging_their_clusters() -> None:
    rulesets = np.array([0, 0, 1, 1])
    channels = np.array([7, 7, 7, 7])
    layout = ClusterLayout([rulesets, channels], np.arange(4))
    rng = np.random.default_rng(2)
    for _ in range(100):
        counts = np.bincount(rulesets[layout.draw(rng)], minlength=2)
        assert (counts % 2 == 0).all()


def test_a_unit_with_pairs_in_two_clusters_of_a_level_is_refused() -> None:
    units = np.array([0, 0, 1])
    with pytest.raises(AmbiguousUnitError):
        ClusterLayout([np.array([0, 1, 1])], units)
    with pytest.raises(AmbiguousUnitError):
        ClusterLayout([np.array([0, 0, 1]), np.array([5, 6, 5])], units)
