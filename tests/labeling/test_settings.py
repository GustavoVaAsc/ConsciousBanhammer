from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from banhammer.core.constants import PARAMS_FILE_NAME
from banhammer.labeling import (
    JUDGE_SECTION,
    LABELING_SECTION,
    PRESORT_SECTION,
    SMALL_JUDGE_SECTION,
    Combination,
    JudgeCallSettings,
    JudgeModelSettings,
    LabelingLocationSettings,
    LabelingSettings,
    PresortSettings,
)
from judge_double import labeling_settings

REPO_ROOT = Path(__file__).resolve().parents[2]


def repository_params() -> dict[str, dict[str, object]]:
    document: dict[str, dict[str, object]] = yaml.safe_load(
        (REPO_ROOT / PARAMS_FILE_NAME).read_text(encoding="utf-8")
    )
    return document


def test_the_repository_params_fill_both_models() -> None:
    document = repository_params()
    labeling = LabelingSettings.model_validate(document[LABELING_SECTION])
    judge = JudgeModelSettings.model_validate(document[JUDGE_SECTION])
    small = JudgeModelSettings.model_validate(document[SMALL_JUDGE_SECTION])
    assert labeling.judge_url.startswith("http://127.0.0.1")
    assert judge.model == "Qwen/Qwen3.5-9B"
    assert small.model == "Qwen/Qwen2.5-7B-Instruct-AWQ"
    assert labeling.max_calls == 2000
    assert labeling.max_invalid_share == 0.2
    assert labeling.max_consecutive_invalid == 10
    assert labeling.letter_prefix_symbols == ("!",)
    assert labeling.letter_prefix_max_letters == 3
    assert labeling.word_prefixes == ("pls", "owo")


def test_the_location_view_reads_only_the_output_directory() -> None:
    document = repository_params()
    location = LabelingLocationSettings.model_validate(document[LABELING_SECTION])
    assert location.output_dir == Path(str(document[LABELING_SECTION]["output_dir"]))


def test_the_judge_view_ignores_the_keys_the_compose_file_reads() -> None:
    assert set(JudgeModelSettings.model_fields) == {"model", "revision"}
    JudgeModelSettings.model_validate(repository_params()[JUDGE_SECTION])
    JudgeModelSettings.model_validate(repository_params()[SMALL_JUDGE_SECTION])


def test_the_judge_revision_must_be_a_full_commit_hash() -> None:
    with pytest.raises(ValidationError):
        JudgeModelSettings(model="m", revision="main")


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1:8000",
        "http://judge.example.com:8000",
        "http://127.0.0.1:8000/v1",
        "http://127.0.0.1:8000?x=1",
        "ftp://127.0.0.1",
        "127.0.0.1:8000",
        "http://user:password@127.0.0.1:8000",  # pragma: allowlist secret
        "http://user@127.0.0.1:8000",
        "http://127.0.0.1:8000@evil.example.com",
        "http://127.0.0.1:notaport",
        "http://127.0.0.1:99999",
        " http://127.0.0.1:8000",
        "http://127.0.0.1:8000 ",
        "http://127.0.0.1:8000\n",
        "http://127.0.0.1:\t8000",
        "http://127.0.0.1:8000\x00",
    ],
)
def test_the_judge_url_must_be_the_origin_of_a_local_http_server(url: str) -> None:
    with pytest.raises(ValidationError):
        labeling_settings(judge_url=url)


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000", "http://localhost:8000/"])
def test_a_local_origin_is_accepted(url: str) -> None:
    assert labeling_settings(judge_url=url).judge_url == url


@pytest.mark.parametrize(
    "prefixes",
    [(), ("!!",), ("!", "!"), (" ",), ("",)],
    ids=["none", "long", "twice", "space", "empty"],
)
def test_prefixes_are_distinct_single_characters(prefixes: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError):
        labeling_settings(command_prefixes=prefixes)


@pytest.mark.parametrize(
    "symbols",
    [(), ("!!",), ("!", "!"), (" ",), ("",), ("a",), ("1",), ("!", "m")],
    ids=["none", "long", "twice", "space", "empty", "letter", "digit", "mixed"],
)
def test_letter_prefix_symbols_are_distinct_single_non_alphanumeric_characters(
    symbols: tuple[str, ...],
) -> None:
    with pytest.raises(ValidationError):
        labeling_settings(letter_prefix_symbols=symbols)


@pytest.mark.parametrize(
    "words",
    [(), ("",), ("Pls",), ("p ls",), ("pls", "pls"), ("pl5",), ("plś",)],
    ids=["none", "empty", "uppercase", "space", "twice", "digit", "non-ascii"],
)
def test_word_prefixes_are_distinct_lowercase_ascii_words(words: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError):
        labeling_settings(word_prefixes=words)


@pytest.mark.parametrize(
    "override",
    [
        {"letter_prefix_max_letters": 0},
        {"letter_prefix_max_letters": 9},
        {"max_invalid_share": -0.1},
        {"max_invalid_share": 1.1},
        {"max_consecutive_invalid": 0},
        {"timeout": 0},
        {"max_attempts": 0},
        {"retry_delay": -1},
        {"max_calls": 0},
        {"sample_size": -1},
    ],
)
def test_limits_must_be_positive(override: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        labeling_settings(**override)


def test_the_letter_count_bound_accepts_one_to_eight() -> None:
    assert labeling_settings(letter_prefix_max_letters=1).letter_prefix_max_letters == 1
    assert labeling_settings(letter_prefix_max_letters=8).letter_prefix_max_letters == 8


def test_the_models_have_no_defaults() -> None:
    assert all(field.is_required() for field in LabelingSettings.model_fields.values())
    assert all(field.is_required() for field in JudgeModelSettings.model_fields.values())


def test_the_repository_params_fill_the_presort_and_call_views() -> None:
    document = repository_params()
    presort = PresortSettings.model_validate(document[PRESORT_SECTION])
    calls = JudgeCallSettings.model_validate(document[LABELING_SECTION])
    assert presort.combination is Combination.MIN
    assert presort.max_calls == 4000
    assert set(JudgeCallSettings.model_fields) == {
        "judge_url",
        "cache_dir",
        "timeout",
        "max_attempts",
        "retry_delay",
    }
    assert calls.cache_dir == LabelingSettings.model_validate(document[LABELING_SECTION]).cache_dir


def test_the_call_view_keeps_the_local_judge_rule() -> None:
    values = {
        "judge_url": "http://judge.example.com:8000",
        "cache_dir": "c",
        "timeout": 1,
        "max_attempts": 1,
        "retry_delay": 0,
    }
    with pytest.raises(ValidationError, match="judge_url"):
        JudgeCallSettings.model_validate(values)


@pytest.mark.parametrize(
    "thresholds",
    [(), (0.0, 0.5), (0.5, 1.0), (0.2, 0.2), (0.5, 0.1), (-0.1,)],
    ids=["empty", "zero", "one", "repeated", "decreasing", "negative"],
)
def test_the_thresholds_are_strictly_increasing_probabilities(
    thresholds: tuple[float, ...],
) -> None:
    with pytest.raises(ValidationError):
        PresortSettings(
            max_calls=1,
            max_unscored_share=0.1,
            combination=Combination.MIN,
            thresholds=thresholds,
        )


def test_the_combination_is_one_of_the_two_known() -> None:
    with pytest.raises(ValidationError):
        PresortSettings.model_validate(
            {"max_calls": 1, "max_unscored_share": 0, "combination": "max", "thresholds": [0.5]}
        )
    assert (
        PresortSettings.model_validate(
            {"max_calls": 1, "max_unscored_share": 0, "combination": "mean", "thresholds": [0.5]}
        ).combination
        is Combination.MEAN
    )


@pytest.mark.parametrize("share", [-0.1, 1.1])
def test_the_unscored_share_is_a_share(share: float) -> None:
    with pytest.raises(ValidationError):
        PresortSettings.model_validate(
            {
                "max_calls": 1,
                "max_unscored_share": share,
                "combination": "min",
                "thresholds": [0.5],
            }
        )
