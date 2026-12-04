from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.messages import (
    ExternalSettings,
    LanguageSettings,
    MiningSettings,
    mining_run_fingerprint,
)
from banhammer.stages import (
    enrichment_build,
    enrichment_commands,
    enrichment_external,
    enrichment_invariants,
    enrichment_mine,
)

PARAMS = Path(PARAMS_FILE_NAME)
PLACEHOLDER_COMMIT = "0" * 40
PLACEHOLDER_SHA = "0" * 64


def section(name: str) -> dict:
    return yaml.safe_load(PARAMS.read_text(encoding="utf-8"))[name]


@pytest.mark.parametrize(
    "module",
    [
        enrichment_mine,
        enrichment_external,
        enrichment_build,
        enrichment_commands,
        enrichment_invariants,
    ],
)
def test_the_stages_load_the_repository_params_with_every_pin_set(module: object) -> None:
    assert module.Params.load(PARAMS)  # type: ignore[attr-defined]


def test_the_mining_settings_refuse_a_toxicity_model_that_is_not_pinned() -> None:
    mining = section("mining")
    mining["toxicity"]["revision"] = PLACEHOLDER_COMMIT
    with pytest.raises(ValidationError, match="not pinned"):
        MiningSettings.model_validate(mining)


def test_the_mining_settings_refuse_a_scam_list_that_is_not_pinned() -> None:
    mining = section("mining")
    mining["scam"]["confirmed"]["sha256"] = PLACEHOLDER_SHA
    with pytest.raises(ValidationError, match="not pinned"):
        MiningSettings.model_validate(mining)


def test_the_external_settings_refuse_a_file_that_is_not_pinned() -> None:
    external = section("external")
    external["haternet"]["files"][0]["sha256"] = PLACEHOLDER_SHA
    with pytest.raises(ValidationError, match="not pinned"):
        ExternalSettings.model_validate(external)


def test_the_enrichment_commands_stage_reads_the_7b_judge() -> None:
    assert "judge_7b.model" in enrichment_commands.Params.read_keys()
    assert "judge.model" not in enrichment_commands.Params.read_keys()


def test_the_mining_fingerprint_follows_the_input_data_and_the_settings() -> None:
    mining = MiningSettings.model_validate(section("mining"))
    language = LanguageSettings.model_validate(
        {key: section("messages")["language"][key] for key in LanguageSettings.model_fields}
    )
    base = mining_run_fingerprint(mining, language, 10, "rev", "inputs-a")
    assert base == mining_run_fingerprint(mining, language, 10, "rev", "inputs-a")
    assert base != mining_run_fingerprint(mining, language, 10, "rev", "inputs-b")
    assert base != mining_run_fingerprint(mining, language, 11, "rev", "inputs-a")
    assert base != mining_run_fingerprint(mining, language, 10, "other", "inputs-a")
