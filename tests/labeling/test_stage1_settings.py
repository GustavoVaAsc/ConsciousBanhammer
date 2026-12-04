from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.labeling import (
    CrisisRuleSettings,
    DevExportSettings,
    HitVariant,
    JudgeCallSettings,
    PilotDirectorySettings,
    PilotSettings,
    Stage1CallSettings,
    Stage1LocationSettings,
    Stage1PromptSettings,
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
        "require_dev_draw": True,
    }
    return PilotSettings.model_validate(values | overrides)


def test_the_repository_params_fill_the_stage1_and_pilot_views() -> None:
    calls = Stage1CallSettings.model_validate(PARAMS["labeling"])
    stage1 = Stage1Settings.model_validate(PARAMS["stage1"])
    pilot_settings = PilotSettings.model_validate(PARAMS["pilot"])
    assert stage1.max_calls == 215000
    assert stage1.hit_threshold == 0.1
    assert stage1.pair_limit is None
    assert stage1.concurrency == 16
    assert stage1.hit_variant is HitVariant.PLAIN
    assert pilot_settings.require_dev_draw is True
    assert not stage1.allow_placeholder_examples
    assert calls.max_consecutive_invalid == 10
    assert stage1.stage2_confidence == 0.8
    assert (pilot_settings.size, pilot_settings.dev_size, pilot_settings.min_per_class) == (
        200,
        400,
        30,
    )
    assert Stage1LocationSettings.model_validate(PARAMS["stage1"]).output_dir == stage1.output_dir
    assert PilotDirectorySettings.model_validate(PARAMS["pilot"]).review_dir == (
        pilot_settings.review_dir
    )
    assert DevExportSettings.model_validate(PARAMS["dev_export"]).size == 100
    assert CrisisRuleSettings.model_validate(PARAMS["policy"]).crisis_rule_ids == (
        "reddit-mentalhealth-07",
        "reddit-mentalhealth-09",
        "reddit-mentalhealth-10",
        "reddit-askdocs-02",
    )


def test_the_call_view_of_stage1_adds_the_unanswered_limits_and_the_texts_directory() -> None:
    assert set(Stage1CallSettings.model_fields) - set(JudgeCallSettings.model_fields) == {
        "output_dir",
        "max_invalid_share",
        "max_consecutive_invalid",
    }


def test_the_stage1_settings_have_no_defaults() -> None:
    for model in (
        Stage1CallSettings,
        Stage1Settings,
        PilotSettings,
        PilotDirectorySettings,
        DevExportSettings,
        CrisisRuleSettings,
    ):
        assert all(field.is_required() for field in model.model_fields.values())


@pytest.mark.parametrize("confidence", [0, -0.1, 1.1])
def test_a_confidence_outside_zero_and_one_is_refused(confidence: float) -> None:
    with pytest.raises(ValidationError):
        Stage1Settings.model_validate(PARAMS["stage1"] | {"stage2_confidence": confidence})


@pytest.mark.parametrize("threshold", [0, -0.1, 1.1])
def test_a_hit_threshold_outside_zero_and_one_is_refused(threshold: float) -> None:
    with pytest.raises(ValidationError):
        Stage1Settings.model_validate(PARAMS["stage1"] | {"hit_threshold": threshold})
    assert Stage1Settings.model_validate(PARAMS["stage1"] | {"hit_threshold": 1}).hit_threshold == 1


@pytest.mark.parametrize("limit", [0, -5])
def test_a_pair_limit_of_zero_or_less_is_refused_and_null_means_all(limit: int) -> None:
    with pytest.raises(ValidationError):
        Stage1Settings.model_validate(PARAMS["stage1"] | {"pair_limit": limit})
    assert Stage1Settings.model_validate(PARAMS["stage1"] | {"pair_limit": 600}).pair_limit == 600
    assert Stage1Settings.model_validate(PARAMS["stage1"] | {"pair_limit": None}).pair_limit is None


def test_a_dev_set_of_no_pairs_is_refused() -> None:
    with pytest.raises(ValidationError):
        DevExportSettings.model_validate({"size": 0})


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
    assert PilotDirectorySettings(review_dir=Path(review_dir)).review_dir == Path(review_dir)


def test_the_directory_view_refuses_what_the_pilot_settings_refuse() -> None:
    with pytest.raises(ValidationError, match="review/messages/pilot"):
        PilotDirectorySettings(review_dir=Path("review/messages/other"))


def test_the_stage1_budget_and_the_placeholder_switch_have_no_defaults() -> None:
    for key in (
        "max_calls",
        "allow_placeholder_examples",
        "hit_threshold",
        "pair_limit",
        "hit_variant",
    ):
        with pytest.raises(ValidationError):
            Stage1Settings.model_validate(
                {name: value for name, value in PARAMS["stage1"].items() if name != key}
            )


@pytest.mark.parametrize("threads", [0, -1, 33])
def test_a_concurrency_of_zero_or_more_than_thirty_two_is_refused(threads: int) -> None:
    with pytest.raises(ValidationError):
        Stage1Settings.model_validate(PARAMS["stage1"] | {"concurrency": threads})
    assert Stage1Settings.model_validate(PARAMS["stage1"] | {"concurrency": 32}).concurrency == 32
    assert Stage1Settings.model_validate(PARAMS["stage1"] | {"concurrency": 1}).concurrency == 1


@pytest.mark.parametrize("variant", ["plain", "evidence"])
def test_the_hit_variant_is_plain_or_evidence(variant: str) -> None:
    settings = Stage1Settings.model_validate(PARAMS["stage1"] | {"hit_variant": variant})
    assert settings.hit_variant is HitVariant(variant)


@pytest.mark.parametrize("variant", ["", "Plain", "quote", None, 1])
def test_any_other_hit_variant_is_refused(variant: object) -> None:
    with pytest.raises(ValidationError):
        Stage1Settings.model_validate(PARAMS["stage1"] | {"hit_variant": variant})


def test_the_prompt_view_of_stage1_reads_the_keys_that_build_the_hit_prompt() -> None:
    view = Stage1PromptSettings.model_validate(PARAMS["stage1"])
    assert set(Stage1PromptSettings.model_fields) == {
        "prompts_dir",
        "concurrency",
        "parent_max_characters",
        "allow_placeholder_examples",
    }
    assert not hasattr(view, "hit_variant")
    assert all(field.is_required() for field in Stage1PromptSettings.model_fields.values())
