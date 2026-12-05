import datetime
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.labeling import (
    HostedCandidateError,
    HostedCandidatesSettings,
    HostedLabellingNotApprovedError,
    Stage1ReadSettings,
    StepBBakeoffSettings,
    StepBLabellingCallSettings,
    StepBLabellingLocationSettings,
    StepBLabellingSettings,
)
from dev_workspace import REPO_ROOT

LEAD = "google/gemma-4-31b-it"
SECOND = "qwen/qwen4-35b-a3b"


def candidate(model: str, provider: str, name: str) -> dict[str, object]:
    return {
        "model": model,
        "provider": provider,
        "provider_name": name,
        "quantization": "fp8",
        "pinned_on": datetime.date(2026, 12, 4),
    }


CANDIDATES = [
    candidate(SECOND, "akashml/fp8", "AkashML"),
    candidate(LEAD, "parasail/fp8", "Parasail"),
]


def labelling(**overrides: object) -> StepBLabellingSettings:
    values: dict[str, object] = {
        "output_dir": "out",
        "pair_limit": None,
        "lead_model": LEAD,
        "second_model": SECOND,
        "agreed_sample_size": 50,
        "concurrency": 8,
        "send_pairs_to_openrouter": True,
    }
    return StepBLabellingSettings.model_validate(values | overrides)


def test_the_two_models_are_named_by_the_ids_of_their_candidates() -> None:
    settings = labelling()
    assert (settings.lead_model, settings.second_model) == (LEAD, SECOND)


def test_the_lead_and_the_second_opinion_must_be_different_models() -> None:
    with pytest.raises(ValidationError, match="different"):
        labelling(second_model=LEAD)


@pytest.mark.parametrize(
    "override",
    [
        {"pair_limit": 0},
        {"agreed_sample_size": -1},
        {"concurrency": 0},
        {"concurrency": 33},
        {"extra": 1},
    ],
)
def test_a_bad_limit_or_an_unknown_key_is_refused(override: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        labelling(**override)


def test_a_smoke_run_and_an_empty_agreed_sample_are_allowed() -> None:
    settings = labelling(pair_limit=5, agreed_sample_size=0)
    assert (settings.pair_limit, settings.agreed_sample_size) == (5, 0)


def test_the_stage_refuses_to_send_pairs_out_until_the_owner_switches_it_on() -> None:
    labelling().require_approval()
    off = labelling(send_pairs_to_openrouter=False)
    with pytest.raises(HostedLabellingNotApprovedError, match="send_pairs_to_openrouter"):
        off.require_approval()


def test_the_real_params_ship_with_the_switch_off_and_the_ledger_not_new() -> None:
    document: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    assert document["stepb_labelling"]["send_pairs_to_openrouter"] is False
    assert document["openrouter"]["start_new_ledger"] is False


def test_the_candidates_view_pins_both_models_to_their_existing_entries() -> None:
    view = HostedCandidatesSettings.model_validate({"candidates": CANDIDATES, "candidate": LEAD})
    lead, second = view.named(LEAD), view.named(SECOND)
    assert (lead.provider, second.provider) == ("parasail/fp8", "akashml/fp8")


def test_a_model_that_is_not_a_candidate_is_an_error_that_names_no_pin() -> None:
    view = HostedCandidatesSettings.model_validate({"candidates": CANDIDATES})
    with pytest.raises(HostedCandidateError, match="not-a-model"):
        view.named("not-a-model")


def test_the_candidates_view_is_the_candidates_of_the_bakeoff_section() -> None:
    document: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    bakeoff = StepBBakeoffSettings.model_validate(document["stepb_bakeoff"])
    view = HostedCandidatesSettings.model_validate(document["stepb_bakeoff"])
    assert view.candidates == bakeoff.candidates
    assert set(HostedCandidatesSettings.model_fields) == {"candidates"}


def test_the_real_params_name_gemma_as_the_lead_and_qwen4_as_the_second_opinion() -> None:
    document: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    settings = StepBLabellingSettings.model_validate(document["stepb_labelling"])
    candidates = HostedCandidatesSettings.model_validate(document["stepb_bakeoff"])
    assert (settings.lead_model, settings.second_model) == (LEAD, SECOND)
    assert candidates.named(LEAD).provider == "parasail/fp8"
    assert candidates.named(SECOND).provider == "akashml/fp8"
    assert settings.pair_limit is None


def test_the_real_params_send_eight_pairs_at_once() -> None:
    document: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    assert StepBLabellingSettings.model_validate(document["stepb_labelling"]).concurrency == 8


def test_the_views_read_only_the_keys_the_stage_needs() -> None:
    assert set(StepBLabellingCallSettings.model_fields) == {
        "cache_dir",
        "output_dir",
        "max_invalid_share",
        "max_consecutive_invalid",
    }
    assert set(Stage1ReadSettings.model_fields) == {
        "output_dir",
        "prompts_dir",
        "hit_threshold",
        "parent_max_characters",
        "allow_placeholder_examples",
        "hit_variant",
    }


def test_the_location_view_reads_only_the_output_directory_of_the_section() -> None:
    document: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    section = document["stepb_labelling"]
    view = StepBLabellingLocationSettings.model_validate(section)
    assert view.output_dir == StepBLabellingSettings.model_validate(section).output_dir
    assert set(StepBLabellingLocationSettings.model_fields) == {"output_dir"}
