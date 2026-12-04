import datetime
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from banhammer.labeling import (
    HostedModelSettings,
    JudgeModelSettings,
    OpenRouterSettings,
    PromptSettings,
    StepBBakeoffSettings,
    StepBStore,
)
from dev_workspace import REPO_ROOT
from openrouter_double import REVISION, hosted_model, openrouter_settings

CANDIDATES = [
    {
        "model": "qwen/qwen3.5-397b-a17b",
        "provider": "parasail/fp8",
        "provider_name": "Parasail",
        "quantization": "fp8",
        "pinned_on": datetime.date(2026, 12, 4),
    },
    {
        "model": "qwen/qwen3.8-27b",
        "provider": "near-ai/fp8",
        "provider_name": "Near AI",
        "quantization": "fp8",
        "pinned_on": datetime.date(2026, 12, 4),
    },
]


def stepb(**overrides: object) -> StepBBakeoffSettings:
    values: dict[str, object] = {
        "output_dir": "out",
        "hit_variant": "plain",
        "hit_threshold": 0.1,
        "pair_limit": None,
        "candidate": "qwen/qwen3.8-27b",
        "candidates": CANDIDATES,
    }
    return StepBBakeoffSettings.model_validate(values | overrides)


def test_the_revision_of_a_hosted_model_is_made_from_provider_quantization_and_date() -> None:
    model = hosted_model()
    assert model.revision == REVISION
    assert isinstance(model, JudgeModelSettings)


def test_a_hosted_model_roundtrips_through_its_own_dump() -> None:
    model = hosted_model()
    assert HostedModelSettings.model_validate(model.model_dump()) == model


FOREIGN_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"  # pragma: allowlist secret


def test_a_revision_that_disagrees_with_its_parts_is_refused() -> None:
    with pytest.raises(ValidationError, match="derived"):
        hosted_model(revision=FOREIGN_REVISION)


def test_a_hosted_model_refuses_an_unknown_key_and_a_bad_provider_slug() -> None:
    with pytest.raises(ValidationError):
        hosted_model(extra="x")
    with pytest.raises(ValidationError):
        hosted_model(provider="two words")


def test_a_hosted_model_serves_as_the_judge_of_a_prompt() -> None:
    settings = PromptSettings(
        judge=hosted_model(),
        crisis_rule_ids=frozenset(),
        parent_max_characters=10,
        hit_variant="plain",
    )
    assert settings.judge.revision == REVISION


@pytest.mark.parametrize(
    "url",
    [
        "http://openrouter.ai/api",
        "https://openrouter.ai.evil.example/api",
        "https://user:pass@openrouter.ai/api",  # pragma: allowlist secret
        "https://openrouter.ai:8443/api",
        "https://openrouter.ai/api/v1",
        "https://openrouter.ai/api?x=1",
        "https://127.0.0.1/api",
    ],
)
def test_the_key_goes_only_to_the_openrouter_api(url: str) -> None:
    with pytest.raises(ValidationError, match="base_url"):
        openrouter_settings(base_url=url)


def test_a_call_must_fit_in_the_cap() -> None:
    with pytest.raises(ValidationError, match="below max_cost_usd"):
        openrouter_settings(max_cost_usd=1.0, max_call_cost_usd=1.0)
    assert isinstance(openrouter_settings(), OpenRouterSettings)


def test_the_selected_candidate_is_the_one_named() -> None:
    assert stepb().selected.provider == "near-ai/fp8"
    assert stepb(candidate="qwen/qwen3.5-397b-a17b").selected.provider == "parasail/fp8"


def test_a_candidate_that_is_not_listed_or_a_model_listed_twice_is_refused() -> None:
    with pytest.raises(ValidationError, match="one of the candidates"):
        stepb(candidate="qwen/other")
    with pytest.raises(ValidationError, match="repeat"):
        stepb(candidates=[CANDIDATES[0], CANDIDATES[0]])


def test_the_settings_have_no_defaults() -> None:
    with pytest.raises(ValidationError):
        StepBBakeoffSettings.model_validate({"output_dir": "out"})


OWNER_CANDIDATES = {
    "qwen/qwen3.5-397b-a17b": ("parasail/fp8", "Parasail"),
    "qwen/qwen4-35b-a3b": ("akashml/fp8", "AkashML"),
    "qwen/qwen3.8-27b": ("near-ai/fp8", "Near AI"),
    "google/gemma-4-31b-it": ("parasail/fp8", "Parasail"),
}


def repository_section() -> StepBBakeoffSettings:
    params = yaml.safe_load((REPO_ROOT / "params.yaml").read_text(encoding="utf-8"))
    return StepBBakeoffSettings.model_validate(params["stepb_bakeoff"])


def test_the_candidates_of_params_yaml_are_the_four_pins_of_the_owner() -> None:
    section = repository_section()
    assert {c.model: (c.provider, c.provider_name) for c in section.candidates} == OWNER_CANDIDATES
    assert {c.pinned_on for c in section.candidates} == {datetime.date(2026, 12, 4)}
    assert {c.quantization for c in section.candidates} == {"fp8"}
    assert (section.candidate, section.pair_limit) == ("google/gemma-4-31b-it", None)


@pytest.mark.parametrize("model", sorted(OWNER_CANDIDATES))
def test_every_candidate_is_selectable_and_gets_a_safe_report_name(
    model: str, tmp_path: Path
) -> None:
    candidate = repository_section().model_copy(update={"candidate": model}).selected
    assert candidate.revision == (
        f"provider={candidate.provider};quantization=fp8;pinned_on=2026-12-04"
    )
    path = StepBStore(tmp_path).report_path(model, candidate.provider, "abc123", None)
    assert path.parent == tmp_path
    assert path.name.startswith("stepb_bakeoff_") and "/" not in path.name


def test_the_four_candidates_write_four_different_reports(tmp_path: Path) -> None:
    section = repository_section()
    names = {
        StepBStore(tmp_path).report_path(c.model, c.provider, "abc123", 5).name
        for c in section.candidates
    }
    assert len(names) == 4
    assert "stepb_bakeoff_google-gemma-4-31b-it_parasail-fp8_abc123_first5.json" in names
