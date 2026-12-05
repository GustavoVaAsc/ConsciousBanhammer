from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.labeling import (
    HostedCandidatesSettings,
    HostedLabellingNotApprovedError,
    HostedLedgerSettings,
    SyntheticCheckLocationSettings,
    SyntheticCheckSettings,
    VerdictPromptSettings,
)
from dev_workspace import REPO_ROOT

LEAD = "google/gemma-4-31b-it"
SECOND = "qwen/qwen4-35b-a3b"


def check(**overrides: object) -> SyntheticCheckSettings:
    values: dict[str, object] = {
        "input_dir": "in",
        "example_limit": None,
        "output_dir": "out",
        "lead_model": LEAD,
        "second_model": SECOND,
        "concurrency": 8,
        "send_pairs_to_openrouter": True,
    }
    return SyntheticCheckSettings.model_validate(values | overrides)


def shipped() -> dict[str, Any]:
    document: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    return document


def test_the_two_models_must_be_different() -> None:
    with pytest.raises(ValidationError, match="different"):
        check(second_model=LEAD)


@pytest.mark.parametrize(
    "override",
    [
        {"concurrency": 0},
        {"concurrency": 33},
        {"example_limit": 0},
        {"example_limit": -1},
        {"lead_model": ""},
        {"extra": 1},
    ],
)
def test_a_bad_limit_or_an_unknown_key_is_refused(override: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        check(**override)


def test_the_switch_off_refuses_to_send_anything() -> None:
    with pytest.raises(HostedLabellingNotApprovedError, match="synthetic_check"):
        check(send_pairs_to_openrouter=False).require_approval()
    check().require_approval()


def test_the_shipped_params_are_valid_and_the_switch_is_off() -> None:
    section = shipped()["synthetic_check"]
    settings = SyntheticCheckSettings.model_validate(section)
    assert settings.send_pairs_to_openrouter is False
    assert settings.example_limit is None
    assert (settings.input_dir, settings.output_dir) == (
        Path("data/synthetic"),
        Path("data/labeling/synthetic_check"),
    )
    candidates = HostedCandidatesSettings.model_validate(
        {"candidates": shipped()["stepb_bakeoff"]["candidates"]}
    )
    assert candidates.named(settings.lead_model).model == LEAD
    assert candidates.named(settings.second_model).model == SECOND


def test_the_shipped_models_are_those_of_the_hosted_labelling() -> None:
    document = shipped()
    assert document["synthetic_check"]["lead_model"] == document["stepb_labelling"]["lead_model"]
    assert (
        document["synthetic_check"]["second_model"] == document["stepb_labelling"]["second_model"]
    )


def test_a_downstream_stage_reads_only_the_output_directory() -> None:
    location = SyntheticCheckLocationSettings.model_validate(shipped()["synthetic_check"])
    assert location.output_dir == Path("data/labeling/synthetic_check")


def test_the_views_of_other_sections_ignore_their_other_keys() -> None:
    document = shipped()
    ledger = HostedLedgerSettings.model_validate(document["labeling"])
    assert ledger.cache_dir == Path(document["labeling"]["cache_dir"])
    prompt = VerdictPromptSettings.model_validate(document["stage1"])
    assert prompt.parent_max_characters == document["stage1"]["parent_max_characters"]


def test_a_smoke_limit_of_one_or_more_examples_is_allowed() -> None:
    assert check(example_limit=1).example_limit == 1
    assert check(example_limit=None).example_limit is None
