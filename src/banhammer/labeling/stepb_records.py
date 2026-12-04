"""The report of the Step-B comparison: provenance, counts and scores, never a message text.

Pair ids, rule ids and numbers only (H12).
"""

import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from banhammer.core.constants import Verdict
from banhammer.labeling.constants import HitVariant


class StepBRecord(BaseModel):
    """Base of the Step-B records: frozen, no unknown keys."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class StepBFailure(StrEnum):
    """Why the hosted judge left a pair unanswered in Step B."""

    REFUSED = "refused"
    TRUNCATED = "truncated"
    LOGPROB_ERROR = "logprob_error"
    CITATION_ERROR = "citation_error"
    FAILED = "failed"


class PairResult(StepBRecord):
    """What the two steps made of one labelled pair, beside the owner's label.

    `hit_rule_ids` are the rules Step A flagged. A pair with none is a pass: `verdict` is V0
    and no call was made for it. For a pair with hits, `verdict` and `rule_ids` are the answer of
    Step B, or `verdict` is null and `failure` says why there is none.
    """

    pair_id: str
    owner_verdict: Verdict
    owner_rule_ids: tuple[str, ...]
    hit_rule_ids: tuple[str, ...]
    verdict: Verdict | None
    rule_ids: tuple[str, ...]
    failure: StepBFailure | None


class ViolationScore(StepBRecord):
    """Violation (V1 to V3) against V0, over the answered pairs.

    `precision` is null when no pair is predicted a violation and `recall` is null when the owner
    found none.
    """

    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    precision: float | None
    recall: float | None


class RuleAgreement(StepBRecord):
    """Agreement of the cited rules, over the pairs that are a violation for both.

    `primary_agree` counts the pairs whose first cited rule is the owner's first, and
    `any_agree` those that share at least one cited rule with the owner.
    """

    pairs: int
    primary_agree: int
    any_agree: int


class StepBScores(StepBRecord):
    """The scores of the answered pairs.

    `confusion[owner][judge]` counts the answered pairs the owner gave `owner` and the judge
    `judge`. `accuracy` is the share of answered pairs with the owner's verdict, null when none
    was answered. `violations_without_hit` counts the pairs the owner found a violation in that
    Step A flagged no rule for, which are passes whatever Step B would say.
    """

    answered_pairs: int
    correct_pairs: int
    accuracy: float | None
    violation: ViolationScore
    confusion: dict[Verdict, dict[Verdict, int]]
    rule_agreement: RuleAgreement
    violations_without_hit: int


class StepBUnanswered(StepBRecord):
    """The pairs of Step B the hosted judge left unanswered, by reason and owner verdict."""

    refused: int
    truncated: int
    logprob_error: int
    citation_error: int
    failed: int
    violations: int
    clean: int


class StepBPromptCache(StepBRecord):
    """Whether the provider's prompt cache hit, over the answers a Step-B run used.

    `calls` are the answers counted, from the call cache or the judge (a stored call keeps the
    figure of the paid call). `prompt_tokens` sums their prompt tokens and `cached_tokens` the
    tokens the provider said it served from its prompt cache. `calls_without_figure` counts the
    calls whose reply carried no cached-token figure; those are unknown, not zero, so
    `cached_share` is `cached_tokens` over the prompt tokens of only the calls that carried one
    (null when none did).
    """

    calls: int
    prompt_tokens: int
    cached_tokens: int
    cached_share: float | None
    calls_without_figure: int


class StepBProvenance(StepBRecord):
    """What a Step-B run was made with: the hosted judge, Step A and the prompt.

    `model`, `provider`, `provider_name`, `quantization` and `pinned_on` are the pin of the
    hosted judge, and `revision` what the call cache keys on (a deviation from H16: a hosted
    model has no commit).
    `step_a_model` and `step_a_revision` are the local judge whose cached answers gave the hits,
    at `hit_threshold` for `hit_variant`. `pair_limit` is null for a full run and N for a smoke
    test of N pairs with a hit.
    """

    model: str
    provider: str
    provider_name: str
    quantization: str
    pinned_on: datetime.date
    revision: str
    step_a_model: str
    step_a_revision: str
    hit_variant: HitVariant
    hit_threshold: float
    prompt_version: str
    prompt_hash: str
    examples_are_placeholders: bool
    pair_limit: int | None


class StepBReport(StepBProvenance):
    """The report of one Step-B run: counts, scores, the dollars spent and the result per pair.

    `draw_pairs` are the pairs of the owner's dev draw, of which `skipped_pairs` have the owner's
    "can't judge" record and `unlabelled_pairs` no record. `scanned_pairs` are the labelled pairs,
    every one with a readable Step-A answer, and `hit_pairs` those with at least one hit;
    `evaluated_pairs` are the pairs scored, all the scanned ones, or the drawn ones of a smoke
    test. `step_b_pairs` are the evaluated pairs
    with a hit, which Step B was asked about. `cost_usd_this_run` is what this run was charged and
    `cost_usd_total` what the call cache of the hosted judge holds over every run and model.
    `prompt_cache` says whether the provider's prompt caching hit, over the answers the scored
    pairs used.
    """

    draw_pairs: int
    skipped_pairs: int
    unlabelled_pairs: int
    scanned_pairs: int
    hit_pairs: int
    evaluated_pairs: int
    step_b_pairs: int
    unanswered: StepBUnanswered
    scores: StepBScores
    answers_from_cache: int
    answers_from_judge: int
    transient_failures: int
    cost_usd_this_run: float
    cost_usd_total: float
    prompt_cache: StepBPromptCache
    results: tuple[PairResult, ...]
