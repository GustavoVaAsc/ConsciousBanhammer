from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.labeling import (
    CrisisRuleSettings,
    JudgeCallSettings,
    PilotSettings,
    Stage1CallSettings,
    Stage1LocationSettings,
    Stage1Settings,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PARAMS: dict[str, Any] = yaml.safe_load((REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8"))


def pilot(**overrides: object) -> PilotSettings:
    values: dict[str, object] = {
        "review_dir": "review/messages/pilot",
        "size": 200,
        "dev_size": 400,
        "min_per_class": 30,
    }
    return PilotSettings.model_validate(values | overrides)


def test_the_repository_params_fill_the_stage1_and_pilot_views() -> None:
    calls = Stage1CallSettings.model_validate(PARAMS["labeling"])
    stage1 = Stage1Settings.model_validate(PARAMS["stage1"])
    pilot_settings = PilotSettings.model_validate(PARAMS["pilot"])
    assert stage1.max_calls == 11000
    assert not stage1.allow_placeholder_examples
    assert calls.max_consecutive_invalid == 10
    assert stage1.stage2_confidence == 0.8
    assert (pilot_settings.size, pilot_settings.dev_size, pilot_settings.min_per_class) == (
        200,
        400,
        30,
    )
    assert Stage1LocationSettings.model_validate(PARAMS["stage1"]).output_dir == stage1.output_dir
    assert CrisisRuleSettings.model_validate(PARAMS["policy"]).crisis_rule_ids == (
        "reddit-mentalhealth-07",
        "reddit-mentalhealth-09",
        "reddit-mentalhealth-10",
        "reddit-askdocs-02",
    )


def test_the_call_view_of_stage1_adds_the_unanswered_limits_to_the_call_keys() -> None:
    assert set(Stage1CallSettings.model_fields) - set(JudgeCallSettings.model_fields) == {
        "max_invalid_share",
        "max_consecutive_invalid",
    }


def test_the_stage1_settings_have_no_defaults() -> None:
    for model in (Stage1CallSettings, Stage1Settings, PilotSettings, CrisisRuleSettings):
        assert all(field.is_required() for field in model.model_fields.values())


@pytest.mark.parametrize("confidence", [0, -0.1, 1.1])
def test_a_confidence_outside_zero_and_one_is_refused(confidence: float) -> None:
    with pytest.raises(ValidationError):
        Stage1Settings.model_validate(PARAMS["stage1"] | {"stage2_confidence": confidence})


def test_a_parent_cut_of_zero_characters_is_refused() -> None:
    with pytest.raises(ValidationError):
        Stage1Settings.model_validate(PARAMS["stage1"] | {"parent_max_characters": 0})


def test_the_pilot_minimums_must_fit_the_pilot_and_a_non_empty_dev_set() -> None:
    assert pilot(size=120, dev_size=120).min_per_class == 30
    assert pilot(dev_size=0).dev_size == 0
    with pytest.raises(ValidationError, match="min_per_class"):
        pilot(size=119)
    with pytest.raises(ValidationError, match="min_per_class"):
        pilot(dev_size=119)


@pytest.mark.parametrize(
    "review_dir",
    [
        "review",
        "review/messages",
        "review/messages/pilot2",
        "review/messages/pilots",
        "review/messages/other",
        "review/messages/pilot/../other",
        "/home/someone/review/messages/pilot",
    ],
)
def test_a_review_dir_outside_the_ignored_directory_is_refused(review_dir: str) -> None:
    with pytest.raises(ValidationError, match="review/messages/pilot"):
        pilot(review_dir=review_dir)


@pytest.mark.parametrize("review_dir", ["review/messages/pilot", "review/messages/pilot/run-1"])
def test_the_ignored_directory_and_a_directory_inside_it_are_accepted(review_dir: str) -> None:
    assert pilot(review_dir=review_dir).review_dir == Path(review_dir)


def test_the_stage1_budget_and_the_placeholder_switch_have_no_defaults() -> None:
    for key in ("max_calls", "allow_placeholder_examples"):
        with pytest.raises(ValidationError):
            Stage1Settings.model_validate(
                {name: value for name, value in PARAMS["stage1"].items() if name != key}
            )
