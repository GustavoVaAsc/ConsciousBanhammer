"""Stage "labeling_stage1": the Stage-1 verdict of every pair and the Stage-2 trigger."""

import logging
from collections.abc import Sequence

import numpy as np
import polars as pl

from banhammer.labeling.constants import (
    ANSWER_SOURCE_COLUMN,
    HIT_RULES_COLUMN,
    LANGUAGE_COLUMN,
    MODEL_COLUMN,
    NEEDS_STAGE2_COLUMN,
    PAIR_ID_COLUMN,
    PROMPT_HASH_COLUMN,
    PROMPT_VERSION_COLUMN,
    REVISION_COLUMN,
    RULESET_ID_COLUMN,
    STAGE1_LABEL_COLUMNS,
    VERDICT_COLUMN,
    AnswerSource,
)
from banhammer.labeling.pair_items import seeded_subset, unique_pairs, with_message_text
from banhammer.labeling.position_bias import measure_position_bias
from banhammer.labeling.stage1_labeler import Stage1Labeler
from banhammer.labeling.stage1_metrics import Stage1Metrics, Stage1Provenance, trigger_rates
from banhammer.labeling.stage1_store import Stage1Store
from banhammer.labeling.stage2_trigger import stage2_trigger
from banhammer.rules import Ruleset

logger = logging.getLogger(__name__)


class Stage1Stage:
    """Labels every pair once, marks those that need Stage 2, and writes the labels and metrics.

    The pairs table is in long format, one row per (pair, fold), so each pair is labelled once
    (D42). With `stage1.pair_limit` set, a seeded subset of the pairs is labelled, so a partial
    run can precede the full one; the calls it paid for are in the call cache and the full run
    picks them up. Nothing is written until every pair is answered or given up, so a stop on
    the budget, on a judge failure or on the unanswered limits leaves no half-made labels; the
    calls already paid for are in the call cache, and the next run picks them up. The metrics
    are written last.
    """

    def __init__(
        self,
        labeler: Stage1Labeler,
        store: Stage1Store,
        provenance: Stage1Provenance,
        rulesets: Sequence[Ruleset],
        subset_rng: np.random.Generator,
    ) -> None:
        """Take the labeler, the store, the parameters, the rulesets and the subset generator.

        The rules flagged for discretion and the order of the rules of each ruleset come from
        `rulesets`; `subset_rng` is a generator drawn from a `Seeder` stream, used only when
        `stage1.pair_limit` is set.
        """
        self._subset_rng = subset_rng
        self._labeler = labeler
        self._store = store
        self._provenance = provenance
        self._discretion_rule_ids = {
            rule.rule_id for ruleset in rulesets for rule in ruleset.rules if rule.discretion_flag
        }
        self._rule_orders = {
            ruleset.ruleset_id: tuple(rule.rule_id for rule in ruleset.rules)
            for ruleset in rulesets
        }

    def run(self, pairs: pl.DataFrame, messages: pl.DataFrame) -> Stage1Metrics:
        """Label the pairs of the long `pairs` table, whose messages are in `messages`.

        `pairs` has the columns of the pairs boundary and `messages` has `message_id` and `text`.

        Raises:
            Stage1InputError: A column is missing or a pair's message is not in `messages`.
            MessageSchemaError: The labels break their schema.
            BudgetExceededError, InvalidStreakError, InvalidShareError, JudgeError: see
                `Stage1Labeler.label`.
        """
        pool = with_message_text(unique_pairs(pairs), messages)
        items = seeded_subset(pool, self._provenance.stage1.pair_limit, self._subset_rng)
        answers = self._labeler.label(items)
        labels = self._with_provenance(answers)
        metrics = self._metrics(labels, items, pool.height)
        self._store.write_labels(labels)
        self._store.write_metrics(metrics)
        logger.info(
            "stage 1: %d pairs, %d judged, %d cached, %d refused, %d failed, %d for stage 2",
            metrics.pairs,
            metrics.answered_by_judge,
            metrics.answered_from_cache,
            metrics.unanswered_rejected,
            metrics.unanswered_exhausted,
            metrics.triggers.overall.triggered,
        )
        return metrics

    def _with_provenance(self, answers: pl.DataFrame) -> pl.DataFrame:
        judge = self._provenance.judge
        threshold = self._provenance.stage1.stage2_confidence
        flagged = answers.with_columns(
            pl.lit(self._provenance.prompt_version).alias(PROMPT_VERSION_COLUMN),
            pl.lit(self._provenance.prompt_hash).alias(PROMPT_HASH_COLUMN),
            pl.lit(judge.model).alias(MODEL_COLUMN),
            pl.lit(judge.revision).alias(REVISION_COLUMN),
        )
        trigger = stage2_trigger(flagged, self._discretion_rule_ids, threshold)
        return flagged.with_columns(trigger).select(list(STAGE1_LABEL_COLUMNS))

    def _metrics(self, labels: pl.DataFrame, items: pl.DataFrame, pool_pairs: int) -> Stage1Metrics:
        usage = self._labeler.usage
        grouped = labels.join(
            items.select(PAIR_ID_COLUMN, RULESET_ID_COLUMN, LANGUAGE_COLUMN), on=PAIR_ID_COLUMN
        )
        return Stage1Metrics(
            **self._provenance.model_dump(),
            pool_pairs=pool_pairs,
            pairs=labels.height,
            answered_from_cache=self._count(labels, AnswerSource.CACHE),
            answered_by_judge=self._count(labels, AnswerSource.JUDGE),
            unanswered_rejected=self._count(labels, AnswerSource.REJECTED),
            unanswered_exhausted=self._count(labels, AnswerSource.EXHAUSTED),
            pairs_with_hit=int((labels[HIT_RULES_COLUMN].list.len() > 0).sum()),
            cache_calls_total=usage.cache_calls_total,
            calls_this_run=usage.calls_this_run,
            transient_failures_this_run=usage.transient_failures,
            triggers=trigger_rates(
                grouped.select(LANGUAGE_COLUMN, VERDICT_COLUMN, NEEDS_STAGE2_COLUMN)
            ),
            position_bias=measure_position_bias(grouped, self._rule_orders),
        )

    @staticmethod
    def _count(labels: pl.DataFrame, source: AnswerSource) -> int:
        return int((labels[ANSWER_SOURCE_COLUMN] == source.value).sum())
