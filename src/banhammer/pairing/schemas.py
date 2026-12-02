"""Pandera schemas of the pairing artifacts: the pairs-with-folds boundary of D28 and its tables.

Every schema is strict: no extra columns, no coercion, column order fixed. A frame is validated
through `banhammer.messages.validate_frame`, which reports checks and counts, never row values,
because the pairs hold the text of parent messages (H12).
"""

import pandera.polars as pa
import polars as pl

from banhammer.core.constants import Language
from banhammer.messages import ContextSource
from banhammer.pairing.constants import (
    PAIR_ID_SEPARATOR,
    PARTITION_PATTERN,
    Column,
    LeftOutReason,
)

NON_EMPTY = {"min_value": 1}
LANGUAGES = [language.value for language in Language]


class PairsSchema(pa.DataFrameModel):
    """One row per (message, ruleset) pair, with its partition and the parent it is judged with.

    `partition` is `test` or `fold_<k>` (D11) and is the partition of both the ruleset and the
    message. `parent_message_id`, `parent_channel_id` and `parent_text` are set together, when
    the message replies to a message of its own channel whose text is known (D16);
    `context_source` is then `reply_link`, else `none`.
    """

    pair_id: str = pa.Field(unique=True, str_length=NON_EMPTY)
    ruleset_id: str = pa.Field(str_length=NON_EMPTY)
    message_id: str = pa.Field(str_length=NON_EMPTY)
    language: str = pa.Field(isin=LANGUAGES)
    partition: str = pa.Field(str_matches=PARTITION_PATTERN)
    parent_message_id: str | None = pa.Field(nullable=True, str_length=NON_EMPTY)
    parent_channel_id: str | None = pa.Field(nullable=True, str_length=NON_EMPTY)
    parent_text: str | None = pa.Field(nullable=True, str_length=NON_EMPTY)
    context_source: str = pa.Field(isin=[source.value for source in ContextSource])

    class Config:
        """Strict columns in a fixed order; a message is paired once with each ruleset."""

        strict = True
        ordered = True
        unique = (Column.RULESET_ID, Column.MESSAGE_ID)

    @pa.dataframe_check
    @classmethod
    def pair_id_names_its_parts(cls, data: pa.PolarsData) -> pl.LazyFrame:
        """The pair id is the ruleset id and the message id, so it can be rebuilt from them."""
        expected = pl.col(Column.RULESET_ID) + PAIR_ID_SEPARATOR + pl.col(Column.MESSAGE_ID)
        return data.lazyframe.select(pl.col(Column.PAIR_ID) == expected)

    @pa.dataframe_check
    @classmethod
    def context_follows_the_parent_text(cls, data: pa.PolarsData) -> pl.LazyFrame:
        """The parent id, channel and text and a `reply_link` context are all set or all unset."""
        has_text = pl.col(Column.PARENT_TEXT).is_not_null()
        linked = pl.col(Column.CONTEXT_SOURCE) == ContextSource.REPLY_LINK
        same_id = pl.col(Column.PARENT_MESSAGE_ID).is_not_null() == has_text
        same_channel = pl.col(Column.PARENT_CHANNEL_ID).is_not_null() == has_text
        return data.lazyframe.select(same_id & same_channel & (linked == has_text))


class RulesetPartitionsSchema(pa.DataFrameModel):
    """One row per ruleset: its stratum, its size in rules and the partition it belongs to."""

    ruleset_id: str = pa.Field(unique=True, str_length=NON_EMPTY)
    language: str = pa.Field(isin=LANGUAGES)
    platform: str = pa.Field(str_length=NON_EMPTY)
    rule_count: int = pa.Field(ge=1)
    partition: str = pa.Field(str_matches=PARTITION_PATTERN)

    class Config:
        """Strict columns in a fixed order, no coercion."""

        strict = True
        ordered = True


class MessagePartitionsSchema(pa.DataFrameModel):
    """One row per message of the pool and the partition it was assigned to.

    `partition` is null for a message left out, and `left_out_reason` says why: its partition
    has no ruleset of its language (`no_ruleset`), or its duplicate group was split between
    partitions and another partition kept the group (`group_cut`, D11 step 1), or the command
    filter classed it `command_only` (D39).
    """

    message_id: str = pa.Field(unique=True, str_length=NON_EMPTY)
    channel_id: str = pa.Field(str_length=NON_EMPTY)
    language: str = pa.Field(isin=LANGUAGES)
    dup_group_id: str = pa.Field(str_length=NON_EMPTY)
    partition: str | None = pa.Field(nullable=True, str_matches=PARTITION_PATTERN)
    left_out_reason: str | None = pa.Field(
        nullable=True, isin=[reason.value for reason in LeftOutReason]
    )

    class Config:
        """Strict columns in a fixed order, no coercion."""

        strict = True
        ordered = True

    @pa.dataframe_check
    @classmethod
    def a_message_is_left_out_exactly_when_it_has_no_partition(
        cls, data: pa.PolarsData
    ) -> pl.LazyFrame:
        """A reason is given for every message without a partition and for no other."""
        unassigned = pl.col(Column.PARTITION).is_null()
        return data.lazyframe.select(unassigned == pl.col(Column.LEFT_OUT_REASON).is_not_null())
