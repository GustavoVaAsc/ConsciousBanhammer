import pytest
from pydantic import ValidationError

from banhammer.pairing import (
    InvariantSettings,
    PairingBuildSettings,
    PairingSettings,
)
from pairing_frames import REPOSITORY_PAIRING, build_settings

SECTION = {
    "output_dir": "data/pairs",
    "outer_folds": 5,
    "messages_per_ruleset": 300,
    "heldout_messages_per_ruleset": 180,
    "placement_tolerance": 0.1,
    "fold_size_tolerance": 0.25,
    "fold_language_share_tolerance": 0.15,
}


def test_the_whole_section_is_the_join_of_the_two_views() -> None:
    PairingSettings.model_validate(SECTION)
    PairingBuildSettings.model_validate(SECTION)
    InvariantSettings.model_validate(SECTION)


def test_the_repository_section_is_valid_and_has_five_outer_folds() -> None:
    settings = PairingSettings.model_validate(REPOSITORY_PAIRING)
    assert settings.outer_folds == 5
    held = settings.heldout_messages_per_ruleset
    assert held + 4 * settings.messages_per_other_fold == settings.messages_per_ruleset


def test_the_whole_section_rejects_a_key_no_stage_reads() -> None:
    with pytest.raises(ValidationError):
        PairingSettings.model_validate(SECTION | {"unknown": 1})


@pytest.mark.parametrize("superseded", ["n_folds", "holdout", "holdout_pinned"])
def test_the_keys_of_the_fixed_holdout_are_gone(superseded: str) -> None:
    with pytest.raises(ValidationError):
        PairingSettings.model_validate(SECTION | {superseded: 1})


def test_a_view_ignores_the_keys_of_the_other_view() -> None:
    assert InvariantSettings.model_validate(SECTION).fold_size_tolerance == 0.25
    assert PairingBuildSettings.model_validate(SECTION).placement_tolerance == 0.1


@pytest.mark.parametrize(
    "override",
    [
        {"outer_folds": 1},
        {"messages_per_ruleset": 0},
        {"placement_tolerance": -0.1},
        {"placement_tolerance": 1.5},
        {"fold_language_share_tolerance": 1.5},
    ],
)
def test_out_of_range_values_are_rejected(override: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        PairingSettings.model_validate(SECTION | override)


@pytest.mark.parametrize("view", [PairingBuildSettings, InvariantSettings, PairingSettings])
@pytest.mark.parametrize(
    "override",
    [
        {"heldout_messages_per_ruleset": 181},
        {"heldout_messages_per_ruleset": 59},
        {"heldout_messages_per_ruleset": 301},
        {"messages_per_ruleset": 301},
    ],
)
def test_the_quota_must_split_over_the_folds_with_a_heldout_share_of_at_least_the_even_one(
    view: type[PairingBuildSettings | InvariantSettings | PairingSettings],
    override: dict[str, int],
) -> None:
    with pytest.raises(ValidationError, match="heldout_messages_per_ruleset"):
        view.model_validate(SECTION | override)


def test_the_even_share_is_the_smallest_heldout_quota_and_gives_equal_quotas() -> None:
    settings = build_settings(
        outer_folds=5, messages_per_ruleset=300, heldout_messages_per_ruleset=60
    )
    assert {settings.quota(1, fold) for fold in range(1, 6)} == {60}


def test_the_quota_of_a_ruleset_is_larger_in_its_own_fold() -> None:
    settings = PairingSettings.model_validate(SECTION)
    assert [settings.quota(2, fold) for fold in range(1, 6)] == [30, 180, 30, 30, 30]


def test_a_missing_key_is_rejected_because_there_are_no_defaults() -> None:
    incomplete = {key: value for key, value in SECTION.items() if key != "outer_folds"}
    with pytest.raises(ValidationError):
        PairingBuildSettings.model_validate(incomplete)
