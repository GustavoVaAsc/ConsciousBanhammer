"""The parent message that gives a pair its context (D16: K = 1 explicit parent).

Functional module: one stateless join of the pool, the raw messages and the paired message ids.

The messages boundary links a reply to its parent only when the parent is in the pool; a reply
whose parent was not sampled has `context_source` none there, though the raw messages hold the
parent. Pairing looks such a parent up in the raw messages. A parent gives context only when it
has text, sits in the channel of the reply, and is not a pool message cut out of its duplicate
group, whose twin is in another fold. Otherwise the pair has no context.
"""

from dataclasses import dataclass
from enum import StrEnum

import polars as pl
from pydantic import BaseModel, ConfigDict

from banhammer.messages import ContextSource, MinorSexualGuard
from banhammer.pairing.constants import PARENT_FOLD, Column, LeftOutReason

POOL_TEXT = "pool_text"
RAW_TEXT = "raw_text"
POOL_CHANNEL = "pool_channel"
RAW_CHANNEL = "raw_channel"
CHILD_CHANNEL = "child_channel"
PARENT_REASON = "parent_reason"
CHILD_FOLD = "child_fold"
TWIN_TEXT = "twin_text"
TWIN_FOLD = "twin_fold"
TWINNED = "twinned"
MINOR_FLAGGED = "minor_flagged"
OUTCOME = "outcome"


class Outcome(StrEnum):
    """What became of the parent of a message that replies to one."""

    FROM_POOL = "from_pool"
    FROM_RAW = "from_raw"
    MISSING = "missing"
    BLANK = "blank"
    OTHER_CHANNEL = "other_channel"
    GROUP_CUT = "group_cut"
    TWIN_IN_OTHER_FOLD = "twin_in_other_fold"
    MINOR_PARENT = "minor_parent"


class ParentCounts(BaseModel):
    """How the parents of the paired messages were found: counts, never ids or text.

    `linked` messages reply to a message. Of their parents `from_pool` were in the pool and
    `from_raw` only in the raw messages (both used). The rest gave no context: `missing` were in
    neither, `blank` had no text, `other_channel` were in another channel than the reply, and
    `group_cut` were pool messages cut out of their duplicate group, and `twin_in_other_fold`
    were found only in the raw messages and have the same text as a pool message of another fold,
    so using them would show a test fold the text of a training fold. `minor_parent` were flagged
    by the minors guard (D44), so the pair keeps its message and loses its context, which leaves
    the draw of the pair, and so its inclusion probability, as it was. `unassigned` counts the
    used parents that are pool messages in no fold, because they were excluded as `command_only`
    (a parent is context, not paired).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    messages: int
    linked: int
    from_pool: int
    from_raw: int
    missing: int
    blank: int
    other_channel: int
    group_cut: int
    twin_in_other_fold: int
    unassigned: int
    minor_parent: int = 0


@dataclass(frozen=True)
class ParentContext:
    """The resolved parents, one row per message, and the counts of how they were found."""

    frame: pl.DataFrame
    counts: ParentCounts


def resolve_parents(
    message_ids: pl.Series,
    messages: pl.DataFrame,
    raw: pl.LazyFrame,
    message_partitions: pl.DataFrame,
    guard: MinorSexualGuard | None = None,
) -> ParentContext:
    """Find the parent of each message in `message_ids`, in the pool first, then in `raw`.

    The frame has `message_id`, `parent_message_id`, `parent_channel_id`, `parent_text` (null
    without a usable parent) and `context_source`. `raw` is scanned for the parents missing from
    the pool only; `message_partitions` says which pool messages were cut out of their group.
    With a `guard`, a parent it flags gives no context (the frozen build passes none).
    """
    requested = (
        messages.filter(pl.col(Column.MESSAGE_ID).is_in(message_ids.implode()))
        .select(
            Column.MESSAGE_ID,
            pl.col(Column.CHANNEL_ID).alias(CHILD_CHANNEL),
            Column.PARENT_MESSAGE_ID,
        )
        .join(
            message_partitions.select(Column.MESSAGE_ID, pl.col(Column.FOLD).alias(CHILD_FOLD)),
            on=Column.MESSAGE_ID,
            how="left",
        )
    )
    pool_parents = messages.select(
        pl.col(Column.MESSAGE_ID).alias(Column.PARENT_MESSAGE_ID),
        pl.col(Column.TEXT).alias(POOL_TEXT),
        pl.col(Column.CHANNEL_ID).alias(POOL_CHANNEL),
    ).join(
        message_partitions.select(
            pl.col(Column.MESSAGE_ID).alias(Column.PARENT_MESSAGE_ID),
            pl.col(Column.FOLD).alias(PARENT_FOLD),
            pl.col(Column.LEFT_OUT_REASON).alias(PARENT_REASON),
        ),
        on=Column.PARENT_MESSAGE_ID,
        how="left",
    )
    with_pool = requested.join(pool_parents, on=Column.PARENT_MESSAGE_ID, how="left")
    wanted = with_pool.filter(
        pl.col(Column.PARENT_MESSAGE_ID).is_not_null() & pl.col(POOL_TEXT).is_null()
    )[Column.PARENT_MESSAGE_ID]
    raw_parents = (
        raw.filter(pl.col(Column.MESSAGE_ID).is_in(wanted.implode()))
        .select(
            pl.col(Column.MESSAGE_ID).alias(Column.PARENT_MESSAGE_ID),
            pl.col(Column.TEXT).alias(RAW_TEXT),
            pl.col(Column.CHANNEL_ID).alias(RAW_CHANNEL),
        )
        .collect()
    )
    with_raw = with_pool.join(raw_parents, on=Column.PARENT_MESSAGE_ID, how="left")
    twinned = _twinned_messages(with_raw, messages, message_partitions)
    flagged = _minor_parents(with_raw, guard)
    found = (
        with_raw.with_columns(
            pl.col(Column.MESSAGE_ID).is_in(twinned.implode()).alias(TWINNED),
            pl.col(Column.MESSAGE_ID).is_in(flagged.implode()).alias(MINOR_FLAGGED),
        )
        .with_columns(_outcome().alias(OUTCOME))
        .sort(Column.MESSAGE_ID)
    )
    return ParentContext(_context_frame(found), _counts(found))


def _twinned_messages(
    with_raw: pl.DataFrame, messages: pl.DataFrame, message_partitions: pl.DataFrame
) -> pl.Series:
    """The ids of messages whose raw-only parent has the text of a pool message of another fold."""
    twins = (
        messages.select(Column.MESSAGE_ID, pl.col(Column.TEXT).str.strip_chars().alias(TWIN_TEXT))
        .join(
            message_partitions.select(Column.MESSAGE_ID, pl.col(Column.FOLD).alias(TWIN_FOLD)),
            on=Column.MESSAGE_ID,
        )
        .filter(pl.col(TWIN_FOLD).is_not_null())
        .select(TWIN_TEXT, TWIN_FOLD)
        .unique()
    )
    raw_only = with_raw.filter(pl.col(POOL_TEXT).is_null() & pl.col(RAW_TEXT).is_not_null())
    return (
        raw_only.with_columns(pl.col(RAW_TEXT).str.strip_chars().alias(TWIN_TEXT))
        .join(twins, on=TWIN_TEXT)
        .filter(pl.col(TWIN_FOLD) != pl.col(CHILD_FOLD))[Column.MESSAGE_ID]
        .unique()
    )


def _minor_parents(with_raw: pl.DataFrame, guard: MinorSexualGuard | None) -> pl.Series:
    """The ids of messages whose parent text the minors guard flags."""
    empty = pl.Series(Column.MESSAGE_ID, [], dtype=pl.String)
    if guard is None:
        return empty
    texts = with_raw.select(Column.MESSAGE_ID, _parent_text().alias(Column.PARENT_TEXT)).filter(
        pl.col(Column.PARENT_TEXT).is_not_null()
    )
    if texts.is_empty():
        return empty
    flags = pl.Series(guard.flags(texts[Column.PARENT_TEXT].to_list()))
    return texts.filter(flags)[Column.MESSAGE_ID]


def _parent_text() -> pl.Expr:
    return pl.coalesce(pl.col(POOL_TEXT), pl.col(RAW_TEXT))


def _parent_channel() -> pl.Expr:
    return pl.coalesce(pl.col(POOL_CHANNEL), pl.col(RAW_CHANNEL))


def _outcome() -> pl.Expr:
    """The outcome of each linked message; null for a message that replies to nothing."""
    blank = _parent_text().str.strip_chars().str.len_chars() == 0
    return (
        pl.when(pl.col(Column.PARENT_MESSAGE_ID).is_null())
        .then(None)
        .when(_parent_text().is_null())
        .then(pl.lit(Outcome.MISSING.value))
        .when(blank)
        .then(pl.lit(Outcome.BLANK.value))
        .when(_parent_channel() != pl.col(CHILD_CHANNEL))
        .then(pl.lit(Outcome.OTHER_CHANNEL.value))
        .when(pl.col(PARENT_REASON) == LeftOutReason.GROUP_CUT.value)
        .then(pl.lit(Outcome.GROUP_CUT.value))
        .when(pl.col(TWINNED))
        .then(pl.lit(Outcome.TWIN_IN_OTHER_FOLD.value))
        .when(pl.col(MINOR_FLAGGED))
        .then(pl.lit(Outcome.MINOR_PARENT.value))
        .when(pl.col(POOL_TEXT).is_not_null())
        .then(pl.lit(Outcome.FROM_POOL.value))
        .otherwise(pl.lit(Outcome.FROM_RAW.value))
    )


def _context_frame(found: pl.DataFrame) -> pl.DataFrame:
    used = pl.col(OUTCOME).is_in([Outcome.FROM_POOL.value, Outcome.FROM_RAW.value])
    return found.select(
        pl.col(Column.MESSAGE_ID),
        pl.when(used).then(pl.col(Column.PARENT_MESSAGE_ID)).alias(Column.PARENT_MESSAGE_ID),
        pl.when(used).then(_parent_channel()).alias(Column.PARENT_CHANNEL_ID),
        pl.when(used).then(_parent_text()).alias(Column.PARENT_TEXT),
        pl.when(used)
        .then(pl.lit(ContextSource.REPLY_LINK.value))
        .otherwise(pl.lit(ContextSource.NONE.value))
        .alias(Column.CONTEXT_SOURCE),
    )


def _counts(found: pl.DataFrame) -> ParentCounts:
    by_outcome = {
        outcome: found.filter(pl.col(OUTCOME) == outcome.value).height for outcome in Outcome
    }
    unassigned = found.filter(
        (pl.col(OUTCOME) == Outcome.FROM_POOL.value) & pl.col(PARENT_FOLD).is_null()
    ).height
    return ParentCounts(
        messages=found.height,
        linked=found.filter(pl.col(Column.PARENT_MESSAGE_ID).is_not_null()).height,
        from_pool=by_outcome[Outcome.FROM_POOL],
        from_raw=by_outcome[Outcome.FROM_RAW],
        missing=by_outcome[Outcome.MISSING],
        blank=by_outcome[Outcome.BLANK],
        other_channel=by_outcome[Outcome.OTHER_CHANNEL],
        group_cut=by_outcome[Outcome.GROUP_CUT],
        twin_in_other_fold=by_outcome[Outcome.TWIN_IN_OTHER_FOLD],
        unassigned=unassigned,
        minor_parent=by_outcome[Outcome.MINOR_PARENT],
    )
