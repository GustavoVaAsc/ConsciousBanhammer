from pathlib import Path

import pytest
from pydantic import ValidationError

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.core.settings import ParamsFile
from banhammer.evaluation import EVALUATION_SECTION, EvaluationSettings

REPO_ROOT = Path(__file__).resolve().parents[2]
SECTION = {
    "n_resamples": 2000,
    "confidence_level": 0.95,
    "min_slice_size": 30,
    "calibration_bins": 10,
    "min_rulesets": 3,
    "channel_level": True,
}


def test_the_section_of_the_repository_params_file_is_valid() -> None:
    settings = ParamsFile(REPO_ROOT / PARAMS_FILE_NAME).section(
        EVALUATION_SECTION, EvaluationSettings
    )
    assert settings.n_resamples >= 1
    assert settings.confidence_level == 0.95
    assert settings.min_rulesets == 3
    assert settings.channel_level is True


@pytest.mark.parametrize("key", sorted(SECTION))
def test_a_missing_key_is_rejected_because_there_are_no_defaults(key: str) -> None:
    incomplete = {name: value for name, value in SECTION.items() if name != key}
    with pytest.raises(ValidationError):
        EvaluationSettings.model_validate(incomplete)


def test_an_unknown_key_is_rejected() -> None:
    with pytest.raises(ValidationError):
        EvaluationSettings.model_validate(SECTION | {"seed": 1})


@pytest.mark.parametrize(
    "override",
    [
        {"n_resamples": 0},
        {"confidence_level": 0.0},
        {"confidence_level": 1.0},
        {"min_slice_size": 0},
        {"calibration_bins": 0},
        {"min_rulesets": 0},
        {"channel_level": "sometimes"},
    ],
)
def test_out_of_range_values_are_rejected(override: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        EvaluationSettings.model_validate(SECTION | override)
