from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.evaluation import BootstrapShape, PowerSettings
from evaluation_power import power_settings

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_the_power_section_of_params_yaml_is_valid() -> None:
    document = yaml.safe_load((REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8"))
    settings = PowerSettings.model_validate(document["power"])
    assert settings.design.n_pairs == 1500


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
