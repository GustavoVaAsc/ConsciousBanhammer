"""The report of the hit-detector bake-off: provenance, counts and scores, never a message text.

Pair ids, rule ids and numbers only (H12).
"""

from pydantic import BaseModel, ConfigDict

from banhammer.labeling.constants import HitVariant
from banhammer.labeling.dev_records import DevSource


class BakeoffRecord(BaseModel):
    """Base of the bake-off records: frozen, no unknown keys."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class ThresholdScore(BakeoffRecord):
    """How "the largest P(yes) of a pair is at least `threshold`" scores against the violations.

    A pair is a true positive when it is flagged and the owner found a violation (verdict V1 to
    V3), a false positive when it is flagged and the owner found none (V0), and a false negative
    when it is not flagged and the owner found one. `precision` is null when nothing is flagged
    and `recall` is null when the owner found no violation.
    """

    threshold: float
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float | None
    recall: float | None


class ScoreTable(BakeoffRecord):
    """A group of scored pairs: how many, how many are violations, and a score per threshold."""

    pairs: int
    violations: int
    thresholds: tuple[ThresholdScore, ...]


class FalsePositiveHit(BakeoffRecord):
    """One rule of a pair the owner found clean, at which the hit detector's P(yes) is high."""

    pair_id: str
    rule_id: str
    p_yes: float


class UnansweredCounts(BakeoffRecord):
    """The labelled pairs the judge left unanswered, so a reader sees what the scores leave out.

    `truncated` are the pairs with a reply cut off at the token limit, `logprob_error` those whose
    answer came back with logprobs that do not read, and `failed` the rest: refused by the judge
    or every attempt failed (an answer outside the schema, a lost connection). The same
    pairs are counted again by the owner's verdict (`violations`, verdict other than V0, and
    `clean`, V0) and by dev half, because a pair left out of the scores is a hidden false
    negative when the owner found a violation in it.
    """

    truncated: int
    failed: int
    logprob_error: int
    violations: int
    clean: int
    by_half: dict[DevSource, int]


class HitBakeoffProvenance(BakeoffRecord):
    """What a bake-off run was made with: the judge, the hit variant and the prompt.

    `prompt_version` is the version of every request, `verdict-v3+<hash>`, and `prompt_hash` its
    hash part; the hash covers the hit variant. `examples_are_placeholders` is true for a smoke
    run with stand-in few-shot examples.
    """

    model: str
    revision: str
    hit_variant: HitVariant
    prompt_version: str
    prompt_hash: str
    examples_are_placeholders: bool


class HitBakeoffReport(HitBakeoffProvenance):
    """The report of one bake-off run: counts, scores overall and per dev half, and false positives.

    `draw_pairs` are the pairs of the owner's dev draw. Of them `skipped_pairs` have the owner's
    "can't judge" record and `unlabelled_pairs` no record at all, and neither is asked about;
    `unanswered` counts the labelled pairs the judge failed, cut off or left unreadable, which
    are left out of the scores; `scored_pairs` are the rest and `violation_pairs` those of them
    the owner found a violation in. `false_positive_hits` lists, for the pairs the owner found
    clean, every rule whose P(yes) is at least the lowest threshold, the highest first, so a
    reader can see which rules fire on clean messages. `cache_calls_total` is what the bake-off's
    call cache holds for this model, commit and prompt version, which is what its budget counts,
    and `calls_this_run` what this run added to it.
    """

    thresholds: tuple[float, ...]
    draw_pairs: int
    skipped_pairs: int
    unlabelled_pairs: int
    unanswered: UnansweredCounts
    scored_pairs: int
    violation_pairs: int
    cache_calls_total: float
    calls_this_run: float
    overall: ScoreTable
    by_half: dict[DevSource, ScoreTable]
    false_positive_hits: tuple[FalsePositiveHit, ...]
