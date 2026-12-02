"""The `labeling` section of `params.yaml` and the part of `judge` the client reads (D6, D24)."""

import re
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import ConfigDict, Field, field_validator

from banhammer.core.constants import COMMIT_HASH_PATTERN
from banhammer.core.settings import SettingsModel
from banhammer.labeling.constants import (
    CONTROL_CHARACTER_LIMIT,
    JUDGE_URL_SCHEME,
    LOCAL_JUDGE_HOSTS,
    MAX_LETTER_PREFIX_LETTERS,
    WORD_PREFIX_PATTERN,
)


class JudgeModelSettings(SettingsModel):
    """The `judge` keys a client reads: the model and its commit.

    vLLM serves the model under its own id, so `model` is also the name in a request. The view
    ignores the keys the compose file reads (`max_model_len` and the like), so a client
    depends only on the keys it uses. `revision` goes into every cache key (D24).
    """

    model_config = ConfigDict(extra="ignore")

    model: str = Field(min_length=1)
    revision: str = Field(pattern=COMMIT_HASH_PATTERN)


class LabelingSettings(SettingsModel):
    """The `labeling` section of `params.yaml`: the judge endpoint, limits and the command filter.

    `judge_url` is the origin of the judge proxy, on this machine (the key goes in the clear,
    so any other host is rejected; reach a remote box through an SSH tunnel, D3). `timeout` bounds
    one request in seconds, `max_attempts` the tries of one call and `retry_delay` the seconds
    between them. `max_calls` is the budget (D24): a local call costs one unit and the budget
    counts every call kept in the cache, so it bounds the total of all runs. `command_prefixes`
    are the characters that, followed by a letter, make a message a candidate command.
    `letter_prefix_symbols` are the symbols that, after 1 to `letter_prefix_max_letters` ASCII
    letters and directly before a letter or digit, make one too (`m!play`); `word_prefixes` are
    the lowercase words that, followed by a space and a letter, do (`pls meme`). The letter count
    is at most `MAX_LETTER_PREFIX_LETTERS`, so the rule stays a prefix and not any short word.
    `sample_size` is the size of the hand-check sample. `max_invalid_share` is the largest share
    of candidates the judge may leave unanswered (refused or failed) before the stage fails, and
    `max_consecutive_invalid` is how many candidates in a row may end that way before it stops
    early.
    """

    judge_url: str
    cache_dir: Path
    output_dir: Path
    timeout: float = Field(gt=0)
    max_attempts: int = Field(gt=0)
    retry_delay: float = Field(ge=0)
    max_calls: int = Field(gt=0)
    command_prefixes: tuple[str, ...] = Field(min_length=1)
    letter_prefix_symbols: tuple[str, ...] = Field(min_length=1)
    letter_prefix_max_letters: int = Field(gt=0, le=MAX_LETTER_PREFIX_LETTERS)
    word_prefixes: tuple[str, ...] = Field(min_length=1)
    sample_size: int = Field(ge=0)
    max_invalid_share: float = Field(ge=0, le=1)
    max_consecutive_invalid: int = Field(gt=0)

    @field_validator("judge_url")
    @classmethod
    def _require_a_local_judge(cls, url: str) -> str:
        if url != url.strip() or any(ord(character) < CONTROL_CHARACTER_LIMIT for character in url):
            message = "judge_url must not have surrounding whitespace or control characters"
            raise ValueError(message)
        parts = urlsplit(url)
        if parts.scheme != JUDGE_URL_SCHEME or parts.hostname not in LOCAL_JUDGE_HOSTS:
            message = "judge_url must be an http URL of this machine (127.0.0.1 or localhost)"
            raise ValueError(message)
        if parts.username is not None or parts.password is not None or "@" in parts.netloc:
            message = "judge_url must not carry user information"
            raise ValueError(message)
        # https://docs.python.org/3/library/urllib.parse.html: `port` raises ValueError if bad
        parts.port  # noqa: B018

        if parts.path not in {"", "/"} or parts.query or parts.fragment:
            message = "judge_url must be the origin only, without path, query or fragment"
            raise ValueError(message)
        return url

    @field_validator("command_prefixes", "letter_prefix_symbols")
    @classmethod
    def _require_distinct_single_characters(cls, prefixes: tuple[str, ...]) -> tuple[str, ...]:
        if any(len(prefix) != 1 or prefix.isspace() for prefix in prefixes):
            message = (
                "command_prefixes and letter_prefix_symbols must be single non-space characters"
            )
            raise ValueError(message)
        if len(set(prefixes)) != len(prefixes):
            message = "command_prefixes and letter_prefix_symbols must not repeat a character"
            raise ValueError(message)
        return prefixes

    @field_validator("letter_prefix_symbols")
    @classmethod
    def _require_symbols_that_are_not_alphanumeric(
        cls, symbols: tuple[str, ...]
    ) -> tuple[str, ...]:
        if any(symbol.isalnum() for symbol in symbols):
            message = "letter_prefix_symbols must not be letters or digits"
            raise ValueError(message)
        return symbols

    @field_validator("word_prefixes")
    @classmethod
    def _require_distinct_lowercase_words(cls, words: tuple[str, ...]) -> tuple[str, ...]:
        if any(re.fullmatch(WORD_PREFIX_PATTERN, word) is None for word in words):
            message = "word_prefixes must be lowercase ASCII words"
            raise ValueError(message)
        if len(set(words)) != len(words):
            message = "word_prefixes must not repeat a word"
            raise ValueError(message)
        return words


class LabelingLocationSettings(SettingsModel):
    """The one `labeling` key a downstream stage reads: where the command flags are."""

    model_config = ConfigDict(extra="ignore")

    output_dir: Path
