from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.labeling import HitBakeoffSettings, HitVariant

REPO_ROOT = Path(__file__).resolve().parents[2]
PARAMS: dict[str, Any] = yaml.safe_load((REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8"))


def settings(**overrides: object) -> HitBakeoffSettings:
    return HitBakeoffSettings.model_validate(PARAMS["hit_bakeoff"] | overrides)


def test_the_repository_params_fill_the_bakeoff_settings() -> None:
    loaded = settings()
    assert loaded.output_dir == Path("data/labeling/hit_bakeoff")
    assert loaded.hit_variant is HitVariant.PLAIN
    assert loaded.max_calls > 0
    assert list(loaded.thresholds) == sorted(set(loaded.thresholds))
    assert 0.5 in loaded.thresholds


def test_the_bakeoff_settings_have_no_defaults() -> None:
    for key in PARAMS["hit_bakeoff"]:
        with pytest.raises(ValidationError):
            HitBakeoffSettings.model_validate(
                {name: value for name, value in PARAMS["hit_bakeoff"].items() if name != key}
            )


@pytest.mark.parametrize("limit", [0, -1])
def test_a_budget_of_no_calls_is_refused(limit: int) -> None:
    with pytest.raises(ValidationError):
        settings(max_calls=limit)


@pytest.mark.parametrize("thresholds", [[], [0.0, 0.5], [-0.1], [1.1], [0.5, 0.5], [0.9, 0.5]])
def test_thresholds_must_be_a_strictly_increasing_list_in_zero_excluded_to_one(
    thresholds: list[float],
) -> None:
    with pytest.raises(ValidationError):
        settings(thresholds=thresholds)


def test_a_threshold_of_exactly_one_is_allowed() -> None:
    assert settings(thresholds=[0.5, 1]).thresholds == (0.5, 1)


@pytest.mark.parametrize("variant", ["plain", "evidence"])
def test_the_variant_is_plain_or_evidence(variant: str) -> None:
    assert settings(hit_variant=variant).hit_variant is HitVariant(variant)


@pytest.mark.parametrize("variant", ["", "Plain", "both", None])
def test_any_other_variant_is_refused(variant: object) -> None:
    with pytest.raises(ValidationError):
        settings(hit_variant=variant)
