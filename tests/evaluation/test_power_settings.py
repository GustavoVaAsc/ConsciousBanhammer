from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.evaluation import BootstrapShape, PowerSettings, StudyDesign
from evaluation_power import design, power_settings

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_the_power_section_of_params_yaml_is_valid() -> None:
    document = yaml.safe_load((REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8"))
    settings = PowerSettings.model_validate(document["power"])
    assert settings.design.outer_folds == 5
    assert settings.design.heldout_rulesets == 28
    assert settings.design.n_pairs == 28 * 300


def test_the_bootstrap_of_the_simulation_has_its_own_size_and_the_level_of_alpha() -> None:
    settings = power_settings().bootstrap_settings(BootstrapShape(channel_level=False))
    assert settings.n_resamples == power_settings().n_bootstrap
    assert settings.confidence_level == pytest.approx(0.95)
    assert not settings.channel_level


def test_the_view_of_the_evaluation_section_ignores_the_other_keys() -> None:
    shape = BootstrapShape.model_validate({"channel_level": True, "n_resamples": 2000})
    assert shape.channel_level


def test_the_cluster_shares_of_the_latent_variance_must_leave_room_for_the_pair() -> None:
    with pytest.raises(ValidationError, match="sum to less than 1"):
        power_settings(correlation={"icc_ruleset": 0.6, "icc_channel": 0.4})


def test_a_gain_must_leave_the_baseline_a_positive_accuracy() -> None:
    with pytest.raises(ValidationError, match="smaller than the held-out accuracy"):
        power_settings(effects={"heldout_accuracy": 0.3, "gain_over_flat": 0.4})


@pytest.mark.parametrize("key", ["alpha", "target_power"])
def test_alpha_and_the_target_power_are_probabilities(key: str) -> None:
    document = yaml.safe_load((REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8"))["power"]
    with pytest.raises(ValidationError):
        PowerSettings.model_validate(document | {key: 1.0})


CROSS_VALIDATION = {"outer_folds": 5, "heldout_rulesets": 28, "seen_rulesets": 0}


def test_a_hold_out_design_keeps_every_pair_of_a_ruleset_in_its_own_stratum() -> None:
    plain = design(heldout_rulesets=2, seen_rulesets=3, pairs_per_ruleset=300)
    assert plain.outer_folds is None
    assert plain.n_pairs == 1500
    assert (plain.held_out_stratum.rulesets, plain.held_out_stratum.pairs_per_ruleset) == (2, 300)
    assert (plain.seen_stratum.rulesets, plain.seen_stratum.pairs_per_ruleset) == (3, 300)


def test_in_cross_validation_a_ruleset_is_held_out_on_one_fold_and_seen_on_the_rest() -> None:
    cross = design(pairs_per_ruleset=300, **CROSS_VALIDATION)
    assert (cross.held_out_stratum.rulesets, cross.held_out_stratum.pairs_per_ruleset) == (28, 60)
    assert (cross.seen_stratum.rulesets, cross.seen_stratum.pairs_per_ruleset) == (28, 240)
    assert cross.n_pairs == 28 * 300


def test_a_hold_out_design_needs_seen_rulesets() -> None:
    with pytest.raises(ValidationError, match="seen_rulesets"):
        design(seen_rulesets=0)


def test_a_cross_validation_design_has_no_separate_seen_rulesets() -> None:
    with pytest.raises(ValidationError, match="seen_rulesets"):
        design(outer_folds=5, seen_rulesets=3)


@pytest.mark.parametrize("folds", [1, 0])
def test_cross_validation_needs_at_least_two_folds(folds: int) -> None:
    with pytest.raises(ValidationError):
        design(**CROSS_VALIDATION | {"outer_folds": folds})


def test_a_ruleset_needs_a_pair_in_each_fold() -> None:
    with pytest.raises(ValidationError, match="pairs_per_ruleset"):
        design(pairs_per_ruleset=4, **CROSS_VALIDATION)


def test_the_grid_of_a_cross_validation_design_cannot_sweep_the_seen_rulesets() -> None:
    document = yaml.safe_load((REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8"))["power"]
    grid = document["grid"] | {"seen_rulesets": [4]}
    with pytest.raises(ValidationError, match="seen_rulesets"):
        PowerSettings.model_validate(document | {"grid": grid})


def skewed_design(held_out: int) -> StudyDesign:
    base = design(pairs_per_ruleset=300, **CROSS_VALIDATION)
    return StudyDesign.model_validate(base.model_dump() | {"heldout_pairs_per_ruleset": held_out})


def test_a_skewed_cross_validation_design_has_more_pairs_in_the_fold_that_holds_a_ruleset_out() -> (
    None
):
    skewed = skewed_design(180)
    assert (skewed.held_out_stratum.rulesets, skewed.held_out_stratum.pairs_per_ruleset) == (
        28,
        180,
    )
    assert (skewed.seen_stratum.rulesets, skewed.seen_stratum.pairs_per_ruleset) == (28, 120)
    assert skewed.pairs_per_other_fold == 30
    assert skewed.n_pairs == 28 * 300


@pytest.mark.parametrize("held_out", [59, 301, 181])
def test_the_heldout_pairs_must_be_between_the_even_share_and_the_total_and_split_the_rest(
    held_out: int,
) -> None:
    with pytest.raises(ValidationError, match="heldout_pairs_per_ruleset"):
        skewed_design(held_out)


def test_a_hold_out_design_has_no_heldout_pairs_per_ruleset() -> None:
    with pytest.raises(ValidationError, match="heldout_pairs_per_ruleset"):
        design(heldout_pairs_per_ruleset=40)
