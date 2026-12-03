import pytest
from pydantic import ValidationError

from banhammer.core.constants import Language
from banhammer.pairing import (
    HoldoutSettings,
    InvariantSettings,
    PairingBuildSettings,
    PairingSettings,
)
from pairing_frames import build_settings

SECTION = {
    "output_dir": "data/pairs",
    "n_folds": 3,
    "holdout": {"en": 1, "es": 1},
    "holdout_pinned": [],
    "messages_per_ruleset": 300,
    "repair_max_tries": 10,
    "placement_tolerance": 0.1,
    "fold_size_tolerance": 0.25,
    "holdout_share_tolerance": 0.1,
}


def test_the_whole_section_is_the_join_of_the_two_views() -> None:
    PairingSettings.model_validate(SECTION)
    PairingBuildSettings.model_validate(SECTION)
    InvariantSettings.model_validate(SECTION)


def test_the_whole_section_rejects_a_key_no_stage_reads() -> None:
    with pytest.raises(ValidationError):
        PairingSettings.model_validate(SECTION | {"unknown": 1})


def test_a_view_ignores_the_keys_of_the_other_view() -> None:
    assert InvariantSettings.model_validate(SECTION).fold_size_tolerance == 0.25


@pytest.mark.parametrize(
    "override",
    [
        {"n_folds": 1},
        {"messages_per_ruleset": 0},
        {"repair_max_tries": -1},
        {"placement_tolerance": -0.1},
        {"placement_tolerance": 1.5},
        {"holdout": {"en": -1, "es": 1}},
    ],
)
def test_out_of_range_values_are_rejected(override: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        PairingBuildSettings.model_validate(SECTION | override)


def test_the_pinned_holdout_is_read_as_a_tuple_of_ruleset_ids() -> None:
    settings = PairingBuildSettings.model_validate(SECTION | {"holdout_pinned": ["a", "b"]})
    assert settings.holdout_pinned == ("a", "b")
    assert build_settings().holdout_pinned == ()


def test_a_ruleset_pinned_twice_is_rejected() -> None:
    with pytest.raises(ValidationError, match="more than once"):
        PairingBuildSettings.model_validate(SECTION | {"holdout_pinned": ["a", "a"]})


def test_a_missing_key_is_rejected_because_there_are_no_defaults() -> None:
    incomplete = {key: value for key, value in SECTION.items() if key != "n_folds"}
    with pytest.raises(ValidationError):
        PairingBuildSettings.model_validate(incomplete)


def test_the_holdout_count_is_read_by_language() -> None:
    holdout = HoldoutSettings(en=2, es=0)
    assert (holdout.count(Language.EN), holdout.count(Language.ES)) == (2, 0)
    assert build_settings().holdout.count(Language.ES) == 1
