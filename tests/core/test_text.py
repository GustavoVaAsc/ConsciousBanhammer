import pytest

from banhammer.core.constants import CLIP_ITEMS, CLIP_LIMIT
from banhammer.core.text import clip, clip_all


def test_a_short_string_is_quoted_whole() -> None:
    assert clip("shadowban") == "'shadowban'"


def test_a_long_string_is_cut_to_the_limit_and_marked() -> None:
    clipped = clip("x" * 10_000)
    assert clipped == repr("x" * CLIP_LIMIT) + "..."
    assert len(clipped) < CLIP_LIMIT + 10


@pytest.mark.parametrize("value", [["secret"] * 50, {"secret": 1}, 10**500, 1.5, None, b"secret"])
def test_anything_but_a_string_is_named_by_its_type_and_never_shown(value: object) -> None:
    assert clip(value) == type(value).__name__


def test_a_list_shows_the_first_items_clipped_and_counts_the_rest() -> None:
    shown = clip_all([f"id-{index}" * 20 for index in range(CLIP_ITEMS + 3)])
    assert shown.count("'") == 2 * CLIP_ITEMS
    assert shown.endswith("and 3 more")
    assert len(shown) < 20 * (CLIP_LIMIT + 10)


def test_a_short_list_shows_every_item() -> None:
    assert clip_all(["a", "b"]) == "'a', 'b'"
