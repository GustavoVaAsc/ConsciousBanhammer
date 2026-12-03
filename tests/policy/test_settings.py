from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.core.errors import SettingsError
from banhammer.core.settings import ParamsFile
from banhammer.policy import POLICY_SECTION, PolicySettings
from policy_builders import BAN, CONTENT, T1, T4, standard_ladder, standard_settings


def test_the_standard_settings_are_valid() -> None:
    assert standard_settings().ladder.prior_band_floors == (0, 1, 3)


@pytest.mark.parametrize(
    "hint_actions",
    [
        {"Ban": BAN},
        {"immediate  ban": BAN},
        {" ban": BAN},
        {"": BAN},
        {"warning": CONTENT},
    ],
    ids=["capital", "double space", "padded", "empty", "content action"],
)
def test_a_hint_must_be_a_normalised_phrase_mapped_to_a_sanction(
    hint_actions: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        standard_settings(hint_actions=hint_actions)


@pytest.mark.parametrize("crisis_rule_ids", [(), ("reddit-askdocs-02", "reddit-askdocs-02"), ("",)])
def test_crisis_rule_ids_are_a_non_empty_list_of_distinct_ids(
    crisis_rule_ids: tuple[str, ...],
) -> None:
    with pytest.raises(ValidationError):
        standard_settings(crisis_rule_ids=crisis_rule_ids)


@pytest.mark.parametrize("text", ["P29D", "PT700H", "P1W", "P1Y"])
def test_a_hint_phrase_cannot_state_a_timeout_over_28_days(text: str) -> None:
    with pytest.raises(ValidationError):
        PolicySettings.model_validate(
            standard_settings().model_dump() | {"hint_actions": {"long mute": text}}
        )


def test_a_hint_phrase_may_state_a_timeout_of_exactly_28_days() -> None:
    settings = PolicySettings.model_validate(
        standard_settings().model_dump() | {"hint_actions": {"long mute": "P28D"}}
    )
    assert settings.hint_actions["long mute"].duration == timedelta(days=28)


def test_the_standard_ladder_cannot_hold_a_timeout_over_28_days(tmp_path: Path) -> None:
    path = write_params(
        tmp_path,
        "policy:\n"
        "  ladder:\n"
        "    prior_band_floors: [0]\n"
        "    timeouts:\n"
        "      1: [P1D]\n"
        "      2: [P7D]\n"
        "      3: [P29D]\n"
        "  hint_actions:\n"
        "    ban: ban\n"
        "  crisis_rule_ids: [reddit-askdocs-02]\n",
    )
    with pytest.raises(SettingsError, match="ban"):
        ParamsFile(path).section(POLICY_SECTION, PolicySettings)


def test_a_long_hint_phrase_is_clipped_in_the_error() -> None:
    with pytest.raises(ValidationError) as caught:
        standard_settings(hint_actions={"X" * 10_000: BAN})
    assert len(caught.value.errors(include_input=False)[0]["msg"]) < 200


def test_a_missing_key_is_an_error_because_settings_have_no_defaults() -> None:
    with pytest.raises(ValidationError):
        PolicySettings.model_validate({"ladder": standard_ladder().model_dump()})


def test_the_section_is_named_policy() -> None:
    assert POLICY_SECTION == "policy"


def write_params(tmp_path: Path, body: str) -> Path:
    path = tmp_path / PARAMS_FILE_NAME
    path.write_text(body, encoding="utf-8")
    return path


def test_settings_load_from_a_params_file_with_iso_durations(tmp_path: Path) -> None:
    path = write_params(
        tmp_path,
        "policy:\n"
        "  ladder:\n"
        "    prior_band_floors: [0, 2]\n"
        "    timeouts:\n"
        "      1: [PT10M, PT1H]\n"
        "      2: [PT1H, P1D]\n"
        "      3: [P1D, P7D]\n"
        "  hint_actions:\n"
        "    ban: ban\n"
        "    short mute: PT10M\n"
        "  crisis_rule_ids: [reddit-askdocs-02]\n",
    )
    settings = ParamsFile(path).section(POLICY_SECTION, PolicySettings)
    assert settings.ladder.timeouts[3] == (standard_ladder().timeouts[3][0], T4)
    assert settings.hint_actions == {"ban": BAN, "short mute": T1}


def test_a_params_file_with_an_old_style_timeout_name_is_refused(tmp_path: Path) -> None:
    path = write_params(
        tmp_path,
        "policy:\n"
        "  ladder:\n"
        "    prior_band_floors: [0]\n"
        "    timeouts:\n"
        "      1: [timeout_10_minutes]\n"
        "      2: [timeout_1_hour]\n"
        "      3: [timeout_24_hours]\n"
        "  hint_actions:\n"
        "    ban: ban\n"
        "  crisis_rule_ids: [reddit-askdocs-02]\n",
    )
    with pytest.raises(SettingsError, match="duration"):
        ParamsFile(path).section(POLICY_SECTION, PolicySettings)
