"""The rules Stage 1 flagged for each pair, read from its labels (D43)."""

from dataclasses import dataclass
from typing import Self

import polars as pl

from banhammer.labeling.constants import (
    HIT_P_YES_FIELD,
    HIT_RULE_ID_FIELD,
    HIT_RULES_COLUMN,
    MODEL_COLUMN,
    PAIR_ID_COLUMN,
    PROMPT_HASH_COLUMN,
    REVISION_COLUMN,
)
from banhammer.labeling.errors import Stage1HitsError
from banhammer.labeling.hit_detector import HitReading
from banhammer.labeling.stage1_metrics import Stage1Metrics


@dataclass(frozen=True)
class Stage1Identity:
    """The prompt, the local judge and the hit threshold of a Stage-1 run.

    A run builds one from its own parameters and Stage 1 records one in its metrics
    (`of_metrics`); the two must be equal.
    """

    prompt_hash: str
    model: str
    revision: str
    hit_threshold: float

    @classmethod
    def of_metrics(cls, metrics: Stage1Metrics) -> Self:
        """The identity Stage 1 recorded in its metrics file."""
        return cls(
            prompt_hash=metrics.prompt_hash,
            model=metrics.judge.model,
            revision=metrics.judge.revision,
            hit_threshold=metrics.stage1.hit_threshold,
        )


class Stage1Hits:
    """The hits of every pair Stage 1 answered, taken from its labels as they are.

    A label holds the rules whose P(yes) reached `stage1.hit_threshold` in Step A, in the order
    of the ruleset, so they are used as written: Step A is not asked again and the threshold is
    not applied twice. The labels themselves do not record the threshold, but the metrics file
    Stage 1 writes after them does (`Stage1Metrics.stage1`), so the identity the metrics record
    must equal the one of this run, threshold included; this assumes the metrics and the labels
    come from the same Stage-1 run, which DVC guarantees by writing the metrics last and
    declaring both as dependencies. A pair Stage 1 left unanswered (refused, or a failed call)
    has null hits, which is not the same as none, so it has no entry, as has a pair Stage 1
    never labelled.
    """

    def __init__(
        self, labels: pl.DataFrame, expected: Stage1Identity, recorded: Stage1Identity
    ) -> None:
        """Read the hits of `labels`, which must all carry the `expected` prompt and judge.

        `recorded` is the identity Stage 1 wrote in its metrics.

        Raises:
            Stage1HitsError: The metrics record another hit threshold, prompt hash, model or
                revision than `expected`, or a label has another prompt hash, model or
                revision. The message gives counts and the threshold, never an id.
        """
        if recorded != expected:
            message = (
                f"the Stage-1 metrics record a run with hit threshold {recorded.hit_threshold:g}, "
                f"prompt hash {recorded.prompt_hash} and model {recorded.model}, not this run's "
                f"{expected.hit_threshold:g}, {expected.prompt_hash} and {expected.model} (or "
                "another revision): run labeling_stage1 again"
            )
            raise Stage1HitsError(message)
        stale = labels.filter(
            (pl.col(PROMPT_HASH_COLUMN) != expected.prompt_hash)
            | (pl.col(MODEL_COLUMN) != expected.model)
            | (pl.col(REVISION_COLUMN) != expected.revision)
        ).height
        if stale:
            message = (
                f"{stale} of {labels.height} Stage-1 labels were not made with the prompt hash, "
                f"model and revision of this run ({expected.prompt_hash}, {expected.model}): "
                "run labeling_stage1 again"
            )
            raise Stage1HitsError(message)
        answered = labels.filter(pl.col(HIT_RULES_COLUMN).is_not_null())
        self._hits = {
            pair_id: tuple(
                HitReading(rule_id=hit[HIT_RULE_ID_FIELD], p_yes=hit[HIT_P_YES_FIELD])
                for hit in hit_rules
            )
            for pair_id, hit_rules in answered.select(PAIR_ID_COLUMN, HIT_RULES_COLUMN).iter_rows()
        }

    @property
    def pair_ids_with_a_hit(self) -> tuple[str, ...]:
        """The pairs with at least one hit, in the order of the labels."""
        return tuple(pair_id for pair_id, hits in self._hits.items() if hits)

    def hits_of(self, pair_id: str) -> tuple[HitReading, ...] | None:
        """The hits of `pair_id`, empty for a pass, or None when Stage 1 has no answer for it."""
        return self._hits.get(pair_id)
