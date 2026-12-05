"""The settings models of the labeling sections of `params.yaml`, and the keys of `judge`.

The sections are `labeling`, `presort`, `stage1`, `pilot`, `hit_bakeoff`, `stepb_bakeoff`,
`stepb_labelling` and `openrouter`.
"""

import datetime
import itertools
import re
from pathlib import Path
from typing import Self
from urllib.parse import urlsplit

from pydantic import ConfigDict, Field, field_validator, model_validator

from banhammer.core.constants import COMMIT_HASH_PATTERN, Verdict
from banhammer.core.settings import SettingsModel
from banhammer.labeling.constants import (
    CONTROL_CHARACTER_LIMIT,
    DEV_DRAW_DIRECTORY,
    HOSTED_NAME_PATTERN,
    HOSTED_PROVIDER_PATTERN,
    HOSTED_REVISION_TEMPLATE,
    JUDGE_URL_SCHEME,
    LOCAL_JUDGE_HOSTS,
    MAX_CONCURRENCY,
    MAX_LETTER_PREFIX_LETTERS,
    MAX_PROVIDER_NAME_CHARACTERS,
    OPENROUTER_BASE_PATH,
    OPENROUTER_HOST,
    OPENROUTER_URL_SCHEME,
    PILOT_PRIVATE_DIRECTORY,
    WORD_PREFIX_PATTERN,
    Combination,
    HitVariant,
)
from banhammer.labeling.errors import HostedCandidateError, HostedLabellingNotApprovedError


class JudgeModelSettings(SettingsModel):
    """The `judge` keys a client reads: the model and its commit.

    vLLM serves the model under its own id, so `model` is also the name in a request. The view
    ignores the keys the compose file reads (`max_model_len` and the like), so a client
    depends only on the keys it uses. `revision` goes into every cache key (D24).
    """

    model_config = ConfigDict(extra="ignore")

    model: str = Field(min_length=1)
    revision: str = Field(pattern=COMMIT_HASH_PATTERN)


class HostedModelSettings(JudgeModelSettings):
    """A hosted model pinned by what OpenRouter lets one pin: provider, quantization and a date.

    `provider` is the endpoint slug of OpenRouter (`parasail/fp8`), what a request orders and
    what the cache key names; `provider_name` is the display name the reply carries
    (`Parasail`), which the backend checks the reply against; `quantization` is sent too, so the
    pin holds even if the provider adds another quantization. A hosted model has no commit to pin
    (H16), so its `revision`, which goes into every cache key (D24), is made from `provider`,
    `quantization` and `pinned_on` (the day the pairing was read off the OpenRouter endpoints
    listing). It is derived and not written in `params.yaml`; a provider that re-quantizes a
    model under the same name needs a new `pinned_on` or `quantization`, and so gets new keys.
    """

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(pattern=HOSTED_PROVIDER_PATTERN)
    provider_name: str = Field(min_length=1, max_length=MAX_PROVIDER_NAME_CHARACTERS)
    quantization: str = Field(pattern=HOSTED_NAME_PATTERN)
    pinned_on: datetime.date
    revision: str = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _derive_the_revision(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        parts = [data.get("provider"), data.get("quantization"), data.get("pinned_on")]
        if any(part is None for part in parts):
            return data
        derived = HOSTED_REVISION_TEMPLATE.format(
            provider=parts[0], quantization=parts[1], pinned_on=parts[2]
        )
        if data.get("revision", derived) != derived:
            message = (
                "a hosted model's revision is derived from provider, quantization and pinned_on"
            )
            raise ValueError(message)
        return data | {"revision": derived}


class JudgeRetrySettings(SettingsModel):
    """The keys every judge call reads for its retries: `max_attempts` and `retry_delay` seconds.

    `max_attempts` is the tries of one call and `retry_delay` the seconds between them.
    """

    model_config = ConfigDict(extra="ignore")

    max_attempts: int = Field(gt=0)
    retry_delay: float = Field(ge=0)


class OpenRouterSettings(JudgeRetrySettings):
    """The `openrouter` section of `params.yaml`: the hosted judge's endpoint, limits and dollars.

    `base_url` is the origin of OpenRouter plus its API path; the key goes there as a bearer
    token, so any other host, and any scheme but https, is rejected. `timeout` bounds one request
    in seconds. `max_cost_usd` is the hard stop on what the hosted judge may cost in all, over
    every run and model (the call cache of the stage holds the running total): no call starts
    when the total plus `max_call_cost_usd`, the most one call may cost, would reach it. The
    ledger is one file of one workspace, so the cap holds over that file only: a run refuses to
    start when the ledger does not exist, because a new file would start the total at zero, unless
    `start_new_ledger` is true (the owner's decision, for the first run of a workspace). The
    switch works once: a run with it true stops when the ledger exists.

    A failed call is retried after a wait of full jitter: a random number of seconds from 0 to
    the smaller of `retry_max_delay` and `retry_delay` doubled for each failure so far, so
    concurrent calls do not retry in step. A server that asks for a wait (`Retry-After`) is
    obeyed up to `retry_after_max` seconds, and a 429 holds back every new attempt of the same
    client until its wait is over.
    """

    model_config = ConfigDict(extra="forbid")

    base_url: str
    timeout: float = Field(gt=0)
    retry_max_delay: float = Field(ge=0, allow_inf_nan=False)
    retry_after_max: float = Field(ge=0, allow_inf_nan=False)
    max_cost_usd: float = Field(gt=0, allow_inf_nan=False)
    max_call_cost_usd: float = Field(gt=0, allow_inf_nan=False)
    start_new_ledger: bool

    @field_validator("base_url")
    @classmethod
    def _require_the_openrouter_api(cls, url: str) -> str:
        parts = urlsplit(url)
        if (
            parts.scheme != OPENROUTER_URL_SCHEME
            or parts.hostname != OPENROUTER_HOST
            or parts.username is not None
            or parts.password is not None
            or "@" in parts.netloc
            or parts.port is not None
            or parts.path != OPENROUTER_BASE_PATH
            or parts.query
            or parts.fragment
        ):
            message = f"base_url must be {OPENROUTER_URL_SCHEME}://{OPENROUTER_HOST}{OPENROUTER_BASE_PATH}"
            raise ValueError(message)
        return url

    @model_validator(mode="after")
    def _a_call_fits_in_the_cap(self) -> Self:
        if self.max_call_cost_usd >= self.max_cost_usd:
            message = "max_call_cost_usd must be below max_cost_usd"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _the_backoff_grows_from_the_first_delay(self) -> Self:
        if self.retry_max_delay < self.retry_delay:
            message = "retry_max_delay must not be below retry_delay"
            raise ValueError(message)
        return self


class JudgeCallSettings(JudgeRetrySettings):
    """The `labeling` keys every judge call reads: the endpoint, the cache directory and retries.

    `judge_url` is the origin of the judge proxy, on this machine (the key goes in the clear,
    so any other host is rejected; reach a remote box through an SSH tunnel, D3). `cache_dir` is
    where the call cache files are. `timeout` bounds one request in seconds, `max_attempts` the
    tries of one call and `retry_delay` the seconds between them. The view ignores the other keys
    of the section, so a stage that only calls the judge depends on these five alone;
    `LabelingSettings` joins it with the keys of the command filter.
    """

    model_config = ConfigDict(extra="ignore")

    judge_url: str
    cache_dir: Path
    timeout: float = Field(gt=0)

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


class LabelingSettings(JudgeCallSettings):
    """The `labeling` section of `params.yaml`: the judge calls, the budget and the command filter.

    `max_calls` is the budget (D24): a local call costs one unit and the budget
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

    model_config = ConfigDict(extra="forbid")

    output_dir: Path
    max_calls: int = Field(gt=0)
    command_prefixes: tuple[str, ...] = Field(min_length=1)
    letter_prefix_symbols: tuple[str, ...] = Field(min_length=1)
    letter_prefix_max_letters: int = Field(gt=0, le=MAX_LETTER_PREFIX_LETTERS)
    word_prefixes: tuple[str, ...] = Field(min_length=1)
    sample_size: int = Field(ge=0)
    max_invalid_share: float = Field(ge=0, le=1)
    max_consecutive_invalid: int = Field(gt=0)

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


class PresortSettings(SettingsModel):
    """The `presort` section of `params.yaml`: the budget, the score and the validation grid.

    `max_calls` is the budget of the entailment presort (D24), counted like `labeling.max_calls`
    but for the presort prompt only: the queue and the validated decisions, two calls each.
    `combination` turns the P(same) of the two orders into the score the queue is sorted by.
    `thresholds` are the scores at which the validation reports what rejecting everything below
    would cost; they are strictly increasing and between 0 and 1, both excluded.
    `max_unscored_share` is the largest share of all pairs the judge may leave
    unscored (refused, or with an unreadable answer; they are kept with null scores and sorted
    last) before the stage fails.
    """

    max_calls: int = Field(gt=0)
    max_unscored_share: float = Field(ge=0, le=1)
    combination: Combination
    thresholds: tuple[float, ...] = Field(min_length=1)

    @field_validator("thresholds")
    @classmethod
    def _require_increasing_probabilities(cls, thresholds: tuple[float, ...]) -> tuple[float, ...]:
        if any(not 0 < threshold < 1 for threshold in thresholds):
            message = "thresholds must be between 0 and 1, both excluded"
            raise ValueError(message)
        if any(low >= high for low, high in itertools.pairwise(thresholds)):
            message = "thresholds must be strictly increasing"
            raise ValueError(message)
        return thresholds


class Stage1CallSettings(JudgeCallSettings):
    """The `labeling` keys the Stage-1 stage reads: the judge-call keys and the unanswered limits.

    `max_invalid_share` is the largest share of all pairs the judge may leave unanswered, and
    `max_consecutive_invalid` how many in a row may be, before the stage stops. The budget is
    `stage1.max_calls`. `output_dir` is where the command filter wrote the stripped texts of the
    kept commands. The view ignores the other keys of the bot-command filter.
    """

    output_dir: Path

    max_invalid_share: float = Field(ge=0, le=1)
    max_consecutive_invalid: int = Field(gt=0)


class Stage1LocationSettings(SettingsModel):
    """The one `stage1` key a downstream stage reads: where the Stage-1 labels are."""

    model_config = ConfigDict(extra="ignore")

    output_dir: Path


class Stage1Settings(Stage1LocationSettings):
    """The `stage1` section of `params.yaml`: the Stage-1 labelling of the pairs.

    `prompts_dir` holds the few-shot examples file. `max_calls` is the budget in calls of the
    verdict prompt, both steps together, counted for one prompt version (the name and the hash
    of its content) over all runs (D24). `hit_threshold` is the P(yes) at or above which the hit
    detector flags a rule, and `pair_limit` the number of pairs, drawn by seed, that a run
    labels (null for all of them). `concurrency` is the number of threads that send the hit
    detector's calls for one pair at once (at most `MAX_CONCURRENCY`, 32, which also bounds how
    many calls a crash can leave unrecorded in the call cache). `stage2_confidence` is the
    confidence below which a pair goes to Stage 2 (proposal 6.1). `parent_max_characters` is the
    longest parent the prompt shows, cut from its start. `allow_placeholder_examples` lets a
    smoke run use the placeholder few-shot examples; without it the stage refuses them.
    `hit_variant` is how the hit detector answers: `plain` (yes or no) or `evidence` (a quote of
    the target, then yes or no); each variant has its own prompt version, cache keys and budget.
    """

    model_config = ConfigDict(extra="forbid")

    prompts_dir: Path
    max_calls: int = Field(gt=0)
    hit_threshold: float = Field(gt=0, le=1)
    pair_limit: int | None = Field(gt=0)
    concurrency: int = Field(gt=0, le=MAX_CONCURRENCY)
    stage2_confidence: float = Field(gt=0, le=1)
    parent_max_characters: int = Field(gt=0)
    allow_placeholder_examples: bool
    hit_variant: HitVariant


class Stage1PromptSettings(SettingsModel):
    """The `stage1` keys that build the hit prompt and send its calls.

    `prompts_dir` holds the few-shot examples, `concurrency` the threads of the calls of one
    pair, `parent_max_characters` the longest parent shown and `allow_placeholder_examples` the
    smoke-run switch. The view ignores the other keys of the section, so a step that only asks
    the hit detector depends on these four. How the detector answers is the `hit_variant` of the
    step itself (`stage1.hit_variant` for Stage 1, `hit_bakeoff.hit_variant` for the bake-off).
    """

    model_config = ConfigDict(extra="ignore")

    prompts_dir: Path
    concurrency: int = Field(gt=0, le=MAX_CONCURRENCY)
    parent_max_characters: int = Field(gt=0)
    allow_placeholder_examples: bool


class HitBakeoffSettings(SettingsModel):
    """The `hit_bakeoff` section of `params.yaml`: the bake-off of the hit detector's variants.

    `output_dir` is where the reports go, one per variant, model and prompt hash. `hit_variant`
    is the variant the bake-off runs, its own key so that a bake-off never changes the variant
    of Stage 1 (`stage1.hit_variant`, which stays `plain`). `max_calls` is the budget of
    the bake-off's own call cache, counted like `stage1.max_calls` for one prompt version over all
    runs (D24). `thresholds` are the P(yes) values at which "max P(yes) of a pair is at least t"
    is scored against the owner's labels: strictly increasing, above 0 and at most 1.
    """

    output_dir: Path
    hit_variant: HitVariant
    max_calls: int = Field(gt=0)
    thresholds: tuple[float, ...] = Field(min_length=1)

    @field_validator("thresholds")
    @classmethod
    def _require_increasing_probabilities(cls, thresholds: tuple[float, ...]) -> tuple[float, ...]:
        if any(not 0 < threshold <= 1 for threshold in thresholds):
            message = "thresholds must be above 0 and at most 1"
            raise ValueError(message)
        if any(low >= high for low, high in itertools.pairwise(thresholds)):
            message = "thresholds must be strictly increasing"
            raise ValueError(message)
        return thresholds


class StepBBakeoffSettings(SettingsModel):
    """The `stepb_bakeoff` section of `params.yaml`: the comparison of hosted Step-B judges (D43).

    Step A is read from the call cache of the hit bake-off, for `hit_variant` at `hit_threshold`
    (the local Qwen3.5-9B of `judge`), and Step B is asked of `candidate`, one of `candidates`
    per run, through OpenRouter. `output_dir` is where the reports go, one per candidate model,
    provider, prompt hash and `pair_limit`. A `pair_limit` of N makes the run a smoke test: N
    pairs with at least one hit, drawn by seed from the owner's labelled pairs, are asked and
    scored, and nothing else; null runs every labelled pair.
    """

    output_dir: Path
    hit_variant: HitVariant
    hit_threshold: float = Field(gt=0, le=1)
    pair_limit: int | None = Field(gt=0)
    candidate: str = Field(min_length=1)
    candidates: tuple[HostedModelSettings, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _candidate_is_one_of_the_candidates(self) -> Self:
        models = [model.model for model in self.candidates]
        if len(set(models)) != len(models):
            message = "candidates must not repeat a model id"
            raise ValueError(message)
        if self.candidate not in models:
            message = "candidate must be the model id of one of the candidates"
            raise ValueError(message)
        return self

    @property
    def selected(self) -> HostedModelSettings:
        """The candidate this run asks."""
        return next(model for model in self.candidates if model.model == self.candidate)


class HostedCandidatesSettings(SettingsModel):
    """The one `stepb_bakeoff` key the hosted labelling reads: the pinned candidates (D43).

    The labelling pins its two models to entries of `candidates`, never to pins of its own, so
    the provider, quantization and date of a model are written once. The view ignores the other
    keys of the section, which belong to the bake-off.
    """

    model_config = ConfigDict(extra="ignore")

    candidates: tuple[HostedModelSettings, ...] = Field(min_length=1)

    def named(self, model: str) -> HostedModelSettings:
        """The candidate whose model id is `model`.

        Raises:
            HostedCandidateError: No candidate has that id. The message names the id, which is a
                model id and no secret.
        """
        for candidate in self.candidates:
            if candidate.model == model:
                return candidate
        message = f"{model} is not a model of stepb_bakeoff.candidates"
        raise HostedCandidateError(message)


class StepBLabellingLocationSettings(SettingsModel):
    """The one `stepb_labelling` key a downstream stage reads: where the Step-B labels are."""

    model_config = ConfigDict(extra="ignore")

    output_dir: Path


class StepBLabellingSettings(StepBLabellingLocationSettings):
    """The `stepb_labelling` section of `params.yaml`: the hosted Step-B labelling of every pair.

    `lead_model` gives the label of each pair with a hit and `second_model` a second opinion,
    both ids of `stepb_bakeoff.candidates`. `output_dir` is where the labels, the spot-check
    queue and the metrics go. A `pair_limit` of N makes the run a smoke test: N pairs with a
    hit, drawn by seed, are asked and written, and nothing else; null labels every pair.
    `agreed_sample_size` is how many pairs both models agreed on, drawn by seed, follow the
    disagreements in the spot-check queue. `concurrency` is how many pairs are asked at once, one
    per thread, so how many hosted calls are in flight (at most `MAX_CONCURRENCY`, 32, which
    also bounds how many calls a crash can leave unrecorded in the ledger). The stage sends
    private message text to OpenRouter, so it does nothing until the owner sets
    `send_pairs_to_openrouter` to true (`require_approval`).
    """

    model_config = ConfigDict(extra="forbid")

    pair_limit: int | None = Field(gt=0)
    lead_model: str = Field(min_length=1)
    second_model: str = Field(min_length=1)
    agreed_sample_size: int = Field(ge=0)
    concurrency: int = Field(gt=0, le=MAX_CONCURRENCY)
    send_pairs_to_openrouter: bool

    def require_approval(self) -> None:
        """Return when the owner has switched on the sending of pairs to OpenRouter.

        Raises:
            HostedLabellingNotApprovedError: The switch is off.
        """
        if not self.send_pairs_to_openrouter:
            message = (
                "the hosted labelling sends message text to OpenRouter and is off: set "
                "stepb_labelling.send_pairs_to_openrouter to true in params.yaml to run it"
            )
            raise HostedLabellingNotApprovedError(message)

    @model_validator(mode="after")
    def _the_two_models_are_different(self) -> Self:
        if self.lead_model == self.second_model:
            message = "lead_model and second_model must be different models"
            raise ValueError(message)
        return self


class StepBLabellingCallSettings(SettingsModel):
    """The `labeling` keys the hosted labelling reads: where the ledger and the texts are.

    `cache_dir` holds the hosted call cache, the dollar ledger, and `output_dir` the stripped
    texts of the bot commands. `max_invalid_share` and `max_consecutive_invalid` are the two
    limits on pairs a hosted model leaves unanswered. The view ignores the keys of the local
    judge and of the command filter, which this stage never uses.
    """

    model_config = ConfigDict(extra="ignore")

    cache_dir: Path
    output_dir: Path
    max_invalid_share: float = Field(ge=0, le=1)
    max_consecutive_invalid: int = Field(gt=0)


class Stage1ReadSettings(SettingsModel):
    """The `stage1` keys a stage that reads the Stage-1 labels reads, to rebuild their prompt.

    `output_dir` is where the labels are. The rest builds the prompt the labels were made with,
    whose hash the labels carry, so labels of another prompt are refused: the few-shot examples
    in `prompts_dir` (and whether placeholders are allowed), the longest parent shown and the
    variant of the hit detector. `hit_threshold` is the P(yes) the hits in the labels were cut at,
    compared with the one Stage 1 recorded in its metrics. The view ignores the other keys of
    the section.
    """

    model_config = ConfigDict(extra="ignore")

    output_dir: Path
    prompts_dir: Path
    hit_threshold: float = Field(gt=0, le=1)
    parent_max_characters: int = Field(gt=0)
    allow_placeholder_examples: bool
    hit_variant: HitVariant


class CrisisRuleSettings(SettingsModel):
    """The one `policy` key the verdict prompt reads: the crisis rule ids (D40)."""

    model_config = ConfigDict(extra="ignore")

    crisis_rule_ids: tuple[str, ...]


class PilotDirectorySettings(SettingsModel):
    """The one `pilot` key a step that writes to the review area reads: where it writes.

    `review_dir` must be `review/messages/pilot` or a directory inside it, a relative path
    without `..`, because git ignores that whole directory and nothing else of the review area
    (H14). The view ignores the other keys of the section.
    """

    model_config = ConfigDict(extra="ignore")

    review_dir: Path

    @field_validator("review_dir")
    @classmethod
    def _stay_inside_the_ignored_directory(cls, review_dir: Path) -> Path:
        private = PILOT_PRIVATE_DIRECTORY.parts
        if (
            review_dir.is_absolute()
            or ".." in review_dir.parts
            or review_dir.parts[: len(private)] != private
        ):
            message = f"review_dir must be {PILOT_PRIVATE_DIRECTORY} or a directory inside it"
            raise ValueError(message)
        return review_dir


class PilotSettings(PilotDirectorySettings):
    """The `pilot` section of `params.yaml`: the pilot items and the held-back dev set.

    `review_dir` is the directory the export is written to (see `PilotDirectorySettings`). `size`
    is the number of pilot items and `dev_size` that of the held-back dev set for the later judge
    pilot, both stratified by the Stage-1 verdict; `require_dev_draw` makes the export fail when
    the owner's dev draw (`labeling_dev_export`) has not been made, so the pilot can never
    include a pair the owner is about to label; each class gets at least `min_per_class`
    items, or all it has. The minimums must fit in the pilot and in the dev set, unless that is
    empty.
    """

    model_config = ConfigDict(extra="forbid")

    size: int = Field(gt=0)
    dev_size: int = Field(ge=0)
    min_per_class: int = Field(ge=0)
    require_dev_draw: bool

    @model_validator(mode="after")
    def _minimums_fit_in_the_pilot_and_the_dev_set(self) -> Self:
        minimums = self.min_per_class * len(Verdict)
        if minimums > self.size or 0 < self.dev_size < minimums:
            message = (
                "min_per_class times the number of verdict classes must not exceed size, "
                "or dev_size unless that is 0"
            )
            raise ValueError(message)
        return self


class DevDrawLocationSettings(SettingsModel):
    """The one `dev_export` key a step that reads the owner's dev files reads: where they are.

    `draw_dir` is the git-tracked directory that holds the ids-only mirror of the draw and the
    owner's labels: `review/messages` or a directory inside it, but not inside the git-ignored
    pilot directory, a relative path without `..`. The view ignores the other keys of the
    section.
    """

    model_config = ConfigDict(extra="ignore")

    draw_dir: Path

    @field_validator("draw_dir")
    @classmethod
    def _stay_in_the_tracked_review_area(cls, draw_dir: Path) -> Path:
        tracked = DEV_DRAW_DIRECTORY.parts
        ignored = PILOT_PRIVATE_DIRECTORY.parts
        if (
            draw_dir.is_absolute()
            or ".." in draw_dir.parts
            or draw_dir.parts[: len(tracked)] != tracked
            or draw_dir.parts[: len(ignored)] == ignored
        ):
            message = f"draw_dir must be {DEV_DRAW_DIRECTORY} or a tracked directory inside it"
            raise ValueError(message)
        return draw_dir


class DevExportSettings(DevDrawLocationSettings):
    """The `dev_export` section of `params.yaml`: the owner's dev set.

    `size` is the number of unique pairs drawn for the owner to label, half uniformly at random
    and half from the pairs with at least one hit of the hit detector. `draw_dir` is where the
    ids-only mirror of the draw is (see `DevDrawLocationSettings`).
    """

    model_config = ConfigDict(extra="forbid")

    size: int = Field(gt=0)
