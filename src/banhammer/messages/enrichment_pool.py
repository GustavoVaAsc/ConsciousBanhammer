"""The mined and external messages that enrich the frozen pool, in the messages schema (D44).

The frozen pool is never touched. A new message joins it only when it can do so without changing a
frozen row: it must not be a duplicate of a frozen message (it would join a frozen duplicate
group), and must not be the parent of one (it would turn a frozen row's context to `reply_link`).
Duplicate groups of the survivors are recomputed over the survivors alone, so a group id is the
smallest message id of its members, as the messages schema demands.
"""

import logging
from dataclasses import dataclass

import polars as pl
from pydantic import BaseModel, ConfigDict

from banhammer.messages.constants import (
    EXTERNAL_CONFIDENCE,
    EXTERNAL_PLATFORM,
    EXTERNAL_STRATUM,
    EXTERNAL_TIMESTAMP,
    Column,
    ContextSource,
    EnrichedColumn,
    EnrichmentSource,
    MiningColumn,
)
from banhammer.messages.duplicate_groups import DuplicateGrouper
from banhammer.messages.language import LanguageFilter
from banhammer.messages.pool_builder import MESSAGE_COLUMNS
from banhammer.messages.schemas import UTC_MICROSECONDS

logger = logging.getLogger(__name__)

NEW_COLUMNS = (*MESSAGE_COLUMNS, *(column.value for column in EnrichedColumn))
OLD_GROUP = "_old_group"
FROZEN_MEMBERS = "_frozen_members"
MIXED_MEMBERS = "_mixed_members"
COMMAND_ONLY = "command_only"


class EnrichmentPoolCounts(BaseModel):
    """What the pool enrichment kept and dropped, by reason: counts, never ids or text.

    `mined_in` and `external_in` are the messages offered, `dropped_command_only` the mined
    messages the command filter classed `command_only`, `dropped_language` those the language
    identification dropped (by reason), `dropped_parent_of_frozen` those that are the parent of a
    frozen message, `dropped_duplicate_of_frozen` those in a duplicate group with a frozen
    message and `dropped_training_only_twin` the training-only messages in a group with a message
    that is tested. `kept` counts the new messages by source.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mined_in: int
    external_in: int
    dropped_command_only: int
    dropped_language: dict[str, int]
    dropped_parent_of_frozen: int
    dropped_duplicate_of_frozen: int
    dropped_training_only_twin: int
    kept: dict[str, int]


@dataclass(frozen=True)
class NewMessages:
    """The new messages in the messages schema plus the enrichment columns, and the counts.

    `messages` has the columns of `MessagesSchema`, then `enrichment_source`, `training_only` and
    `draw_probability`.
    """

    messages: pl.DataFrame
    counts: EnrichmentPoolCounts


class EnrichedPoolBuilder:
    """Turns the mined and external messages into rows that can join the frozen pool."""

    def __init__(self, language: LanguageFilter, grouper: DuplicateGrouper) -> None:
        """Identify languages with `language` and group duplicates with `grouper`."""
        self._language = language
        self._grouper = grouper

    def build(
        self,
        frozen: pl.DataFrame,
        mined: pl.DataFrame,
        external: pl.DataFrame,
        command_only: frozenset[str],
    ) -> NewMessages:
        """The new messages that can join `frozen`.

        `frozen` is the messages boundary of the frozen pool. `mined` holds the selected raw
        messages with `draw_probability` and `stratum`, `external` the drawn external messages
        (`ExternalMessagesSchema`), and `command_only` the ids the command filter dropped.
        """
        offered = mined.height
        mined_ready = mined.filter(~pl.col(Column.MESSAGE_ID).is_in(list(command_only)))
        identified = self._language.annotate(mined_ready)
        candidates = pl.concat(
            [_from_mined(identified.kept), _from_external(external)], how="vertical_relaxed"
        )
        frozen_parents = frozen[Column.PARENT_MESSAGE_ID].drop_nulls()
        not_parents = candidates.filter(~pl.col(Column.MESSAGE_ID).is_in(frozen_parents.implode()))
        grouped, twin_of_frozen, training_twins = self._group(frozen, not_parents)
        messages = _with_context(grouped, frozen)
        counts = EnrichmentPoolCounts(
            mined_in=offered,
            external_in=external.height,
            dropped_command_only=offered - mined_ready.height,
            dropped_language={reason.value: n for reason, n in identified.dropped.items()},
            dropped_parent_of_frozen=candidates.height - not_parents.height,
            dropped_duplicate_of_frozen=twin_of_frozen,
            dropped_training_only_twin=training_twins,
            kept=_count_by_source(messages),
        )
        logger.info("new pool messages kept by source: %s", counts.kept)
        return NewMessages(messages, counts)

    def _group(self, frozen: pl.DataFrame, new: pl.DataFrame) -> tuple[pl.DataFrame, int, int]:
        columns = (Column.MESSAGE_ID, Column.TEXT, Column.LANGUAGE)
        union = pl.concat([frozen.select(columns), new.select(columns)])
        groups = self._grouper.group(union).groups.rename({Column.DUP_GROUP_ID: OLD_GROUP})
        frozen_groups = groups.filter(
            pl.col(Column.MESSAGE_ID).is_in(frozen[Column.MESSAGE_ID].implode())
        )[OLD_GROUP]
        tagged = new.join(groups, on=Column.MESSAGE_ID, maintain_order="left")
        with_frozen_twin = tagged.filter(pl.col(OLD_GROUP).is_in(frozen_groups.implode()))
        clear = tagged.filter(~pl.col(OLD_GROUP).is_in(frozen_groups.implode()))
        mixed_groups = (
            clear.group_by(OLD_GROUP)
            .agg(pl.col(EnrichedColumn.TRAINING_ONLY).n_unique().alias(MIXED_MEMBERS))
            .filter(pl.col(MIXED_MEMBERS) > 1)[OLD_GROUP]
        )
        twin = pl.col(OLD_GROUP).is_in(mixed_groups.implode()) & pl.col(
            EnrichedColumn.TRAINING_ONLY
        )
        survivors = clear.filter(~twin)
        regrouped = survivors.with_columns(
            pl.col(Column.MESSAGE_ID).min().over(OLD_GROUP).alias(Column.DUP_GROUP_ID)
        ).drop(OLD_GROUP)
        return regrouped, with_frozen_twin.height, clear.height - survivors.height


def _from_mined(kept: pl.DataFrame) -> pl.DataFrame:
    return kept.select(
        Column.MESSAGE_ID,
        Column.SOURCE,
        Column.PLATFORM,
        Column.CHANNEL_ID,
        Column.PARENT_MESSAGE_ID,
        Column.TIMESTAMP,
        Column.TEXT,
        Column.LANGUAGE,
        Column.LANGUAGE_CONFIDENCE,
        Column.IS_MIXED,
        Column.STRATUM,
        pl.lit(EnrichmentSource.MINED.value).alias(EnrichedColumn.ENRICHMENT_SOURCE),
        pl.lit(value=False).alias(EnrichedColumn.TRAINING_ONLY),
        pl.col(MiningColumn.DRAW_PROBABILITY).alias(EnrichedColumn.DRAW_PROBABILITY),
    )


def _from_external(external: pl.DataFrame) -> pl.DataFrame:
    return external.select(
        Column.MESSAGE_ID,
        Column.SOURCE,
        pl.lit(EXTERNAL_PLATFORM).alias(Column.PLATFORM),
        Column.CHANNEL_ID,
        pl.lit(None, dtype=pl.String).alias(Column.PARENT_MESSAGE_ID),
        pl.lit(EXTERNAL_TIMESTAMP).cast(UTC_MICROSECONDS).alias(Column.TIMESTAMP),
        Column.TEXT,
        Column.LANGUAGE,
        pl.lit(EXTERNAL_CONFIDENCE).alias(Column.LANGUAGE_CONFIDENCE),
        pl.lit(value=False).alias(Column.IS_MIXED),
        pl.lit(EXTERNAL_STRATUM, dtype=pl.Int64).alias(Column.STRATUM),
        pl.col(Column.SOURCE).alias(EnrichedColumn.ENRICHMENT_SOURCE),
        EnrichedColumn.TRAINING_ONLY,
        EnrichedColumn.DRAW_PROBABILITY,
    )


def _with_context(new: pl.DataFrame, frozen: pl.DataFrame) -> pl.DataFrame:
    present = pl.concat([frozen[Column.MESSAGE_ID], new[Column.MESSAGE_ID]])
    linked = pl.col(Column.PARENT_MESSAGE_ID).is_in(present.implode())
    return new.with_columns(
        pl.when(linked)
        .then(pl.lit(ContextSource.REPLY_LINK.value))
        .otherwise(pl.lit(ContextSource.NONE.value))
        .alias(Column.CONTEXT_SOURCE)
    ).select(*NEW_COLUMNS)


def _count_by_source(messages: pl.DataFrame) -> dict[str, int]:
    counts = messages[EnrichedColumn.ENRICHMENT_SOURCE].value_counts()
    return dict(zip(counts[EnrichedColumn.ENRICHMENT_SOURCE], counts["count"], strict=True))
