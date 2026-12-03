import numpy as np
import pytest
from scipy.stats import binom

from banhammer.evaluation import Claim
from evaluation_power import HUGE_EFFECT, NO_EFFECT, power_settings, powers, simulator

PAIRED_AND_GAP = [
    Claim.GAIN_OVER_FLAT,
    Claim.GAIN_OVER_LLAMA_GUARD,
    Claim.GENERALIZATION_GAP,
    Claim.CONTRAST_OVER_LLAMA_GUARD,
]
CLEAR_EFFECT = {
    "heldout_accuracy": 0.65,
    "gain_over_flat": 0.1,
    "gain_over_llama_guard": 0.1,
    "seen_accuracy": 0.8,
    "contrast_accuracy": 0.3,
    "llama_guard_contrast_accuracy": 0.2,
}


def sized(n_rulesets: int, per_ruleset: int) -> dict[str, int]:
    return {
        "heldout_rulesets": n_rulesets,
        "seen_rulesets": n_rulesets,
        "pairs_per_ruleset": per_ruleset,
        "contrast_pairs": 10 * n_rulesets,
    }


def test_the_same_seed_gives_the_same_power_and_another_seed_a_different_one() -> None:
    settings = power_settings()
    assert powers(settings, seed=7) == powers(settings, seed=7)
    assert powers(settings, seed=7) != powers(settings, seed=8)


def test_the_power_is_the_share_of_studies_that_detect_the_claim() -> None:
    settings = power_settings()
    result = simulator(settings).simulate(settings.design, np.random.default_rng(0))
    assert [item.claim for item in result] == list(Claim)
    for item in result:
        assert item.power == item.n_detected / settings.n_simulations
        assert item.standard_error == pytest.approx(
            (item.power * (1 - item.power) / settings.n_simulations) ** 0.5
        )
        assert item.adequate == (item.power >= settings.target_power)


def test_a_zero_effect_is_detected_no_more_often_than_alpha_allows() -> None:
    n_simulations = 200
    settings = power_settings(NO_EFFECT, design=sized(10, 40)).model_copy(
        update={"n_simulations": n_simulations, "n_bootstrap": 30}
    )
    result = powers(settings)
    ceiling = binom.ppf(0.999, n_simulations, settings.alpha) / n_simulations
    for claim in PAIRED_AND_GAP:
        assert result[claim.value] <= ceiling


def test_a_huge_effect_is_detected_every_time() -> None:
    effects = HUGE_EFFECT | {"heldout_accuracy": 0.55, "gain_over_flat": 0.5}
    settings = power_settings(effects | {"gain_over_llama_guard": 0.5})
    assert min(powers(settings).values()) >= 0.95


def test_power_grows_with_the_number_of_rulesets() -> None:
    few = powers(power_settings(CLEAR_EFFECT, design=sized(2, 30)))
    many = powers(power_settings(CLEAR_EFFECT, design=sized(20, 30)))
    for claim in (Claim.GAIN_OVER_FLAT, Claim.GENERALIZATION_GAP):
        assert many[claim.value] > few[claim.value] + 0.3


def test_power_grows_with_the_pairs_per_ruleset() -> None:
    small = powers(power_settings(CLEAR_EFFECT, design=sized(6, 15)))
    large = powers(power_settings(CLEAR_EFFECT, design=sized(6, 240)))
    assert large[Claim.GAIN_OVER_FLAT.value] > small[Claim.GAIN_OVER_FLAT.value] + 0.2


def test_power_grows_with_the_number_of_contrast_pairs() -> None:
    few = powers(power_settings(CLEAR_EFFECT, design={"contrast_pairs": 10}))
    many = powers(power_settings(CLEAR_EFFECT, design={"contrast_pairs": 300}))
    assert many[Claim.CONTRAST_OVER_LLAMA_GUARD.value] > few[Claim.CONTRAST_OVER_LLAMA_GUARD.value]


def test_a_higher_intra_ruleset_correlation_lowers_the_power_of_the_gap() -> None:
    def gap(icc_ruleset: float) -> float:
        correlation = {"icc_ruleset": icc_ruleset, "icc_channel": 0.0}
        return powers(power_settings(CLEAR_EFFECT, correlation))[Claim.GENERALIZATION_GAP.value]

    assert gap(0.0) > gap(0.3) + 0.2


def test_a_higher_correlation_between_systems_raises_the_power_of_a_paired_gain() -> None:
    def gain(cluster_agreement: float, pair_agreement: float) -> float:
        correlation = {"cluster_agreement": cluster_agreement, "pair_agreement": pair_agreement}
        settings = power_settings(CLEAR_EFFECT, correlation, design=sized(10, 60))
        return powers(settings)[Claim.GAIN_OVER_FLAT.value]

    assert gain(1.0, 0.9) > gain(0.5, 0.0) + 0.2


def test_cross_validating_every_ruleset_has_more_power_than_holding_two_out() -> None:
    hold_out = power_settings(CLEAR_EFFECT, design=sized(2, 300) | {"seen_rulesets": 3})
    cross = power_settings(
        CLEAR_EFFECT,
        design=sized(10, 300) | {"outer_folds": 5, "seen_rulesets": 0, "contrast_pairs": 20},
    )
    assert powers(cross)[Claim.GAIN_OVER_FLAT.value] > powers(hold_out)[Claim.GAIN_OVER_FLAT.value]
    assert (
        powers(cross)[Claim.GENERALIZATION_GAP.value]
        > powers(hold_out)[Claim.GENERALIZATION_GAP.value]
    )
