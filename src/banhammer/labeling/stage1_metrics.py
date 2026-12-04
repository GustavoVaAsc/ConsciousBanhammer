"""The metrics file of the Stage-1 labelling: provenance, counts and the Stage-2 trigger rates.

Counts and rates only, never a message, a pair id or a rule text (H12).
"""

import polars as pl
from pydantic import BaseModel, ConfigDict

from banhammer.labeling.constants import (
    LANGUAGE_COLUMN,
    NEEDS_STAGE2_COLUMN,
    UNANSWERED_KEY,
    VERDICT_COLUMN,
)
from banhammer.labeling.position_bias import PositionBias
from banhammer.labeling.settings import JudgeModelSettings, Stage1Settings


class TriggerRate(BaseModel):
    """How many pairs of a group there are, how many go to Stage 2, and their share."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pairs: int
    triggered: int
    rate: float


class TriggerRates(BaseModel):
    """The Stage-2 trigger rate overall, by language and by Stage-1 verdict.

    A pair without a Stage-1 answer is in the `unanswered` group of `by_verdict`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    overall: TriggerRate
    by_language: dict[str, TriggerRate]
    by_verdict: dict[str, TriggerRate]


class Stage1Provenance(BaseModel):
    """What a run was made with: the judge, the `stage1` settings and the prompt.

    `examples_are_placeholders` is true when the few-shot examples are marked as stand-ins
    (a smoke run), so a run that is not final says so. `prompt_version` is the version of every
    request of both steps, `verdict-v3+<hash>`, and `prompt_hash` its hash part.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    judge: JudgeModelSettings
    stage1: Stage1Settings
    examples_are_placeholders: bool
    prompt_version: str
    prompt_hash: str


class Stage1Metrics(Stage1Provenance):
    """What a run did, in counts, the Stage-2 trigger rates and the position bias.

    `answered_from_cache` and `answered_by_judge` are the pairs with an answer by where it came
    from; `unanswered_rejected` and `unanswered_exhausted` are those the judge could not answer
    (see `AnswerSource`). `cache_calls_total` is what the call cache holds for this model,
    commit and prompt version, which is what the budget counts (both steps' calls), and
    `calls_this_run` is what this run added to it. `pool_pairs` is the unique pairs there are and
    `pairs` the ones this run labelled, fewer when `stage1.pair_limit` drew a subset;
    `pairs_with_hit` are the labelled pairs with at least one rule the hit detector flagged.
    """

    pool_pairs: int
    pairs: int
    answered_from_cache: int
    answered_by_judge: int
    unanswered_rejected: int
    unanswered_exhausted: int
    pairs_with_hit: int
    cache_calls_total: float
    calls_this_run: float
    transient_failures_this_run: int
    triggers: TriggerRates
    position_bias: PositionBias


def trigger_rates(labels: pl.DataFrame) -> TriggerRates:
    """The trigger rates of `labels`, which has `language`, `verdict` and `needs_stage2`."""
    verdicts = labels.with_columns(pl.col(VERDICT_COLUMN).fill_null(UNANSWERED_KEY))
    return TriggerRates(
        overall=_rate(labels),
        by_language=_rates_by(labels, LANGUAGE_COLUMN),
        by_verdict=_rates_by(verdicts, VERDICT_COLUMN),
    )


def _rates_by(labels: pl.DataFrame, column: str) -> dict[str, TriggerRate]:
    return {
        str(key): _rate(group)
        for (key,), group in labels.sort(column).group_by(column, maintain_order=True)
    }


def _rate(group: pl.DataFrame) -> TriggerRate:
    pairs = group.height
    triggered = int(group[NEEDS_STAGE2_COLUMN].sum())
    return TriggerRate(pairs=pairs, triggered=triggered, rate=triggered / pairs if pairs else 0.0)
