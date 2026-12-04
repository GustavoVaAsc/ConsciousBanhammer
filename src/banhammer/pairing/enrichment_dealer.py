"""Assignment of the new messages of the enriched pool to the folds, leaving the frozen ones alone.

The frozen dealing is never redone (D44). A new message of a channel the frozen pool already
placed goes to that channel's fold. A channel the frozen dealing did not see, a new Discord
channel or an external set (or one thread of it), is dealt into the room the frozen dealing
leaves: the folds start from the messages they already hold, and the targets are an equal share
of each language over the frozen and the new messages together. A duplicate group that the new
channels spread over several folds is cut back to the fold that holds most of it. The messages
of a training-only channel are in no fold: they are never tested.
"""

from collections import Counter, defaultdict

import polars as pl

from banhammer.pairing.channel_fold_assigner import (
    MESSAGE_COLUMNS,
    ChannelDealer,
    cut_groups,
    fold_targets,
)
from banhammer.pairing.constants import Column, LeftOutReason

TRAINING_ONLY = "training_only"
PARTITION_COLUMNS = (*MESSAGE_COLUMNS, Column.FOLD, Column.LEFT_OUT_REASON)


class EnrichmentFoldAssigner:
    """Deals the new messages into the folds the frozen dealing left; no frozen message moves."""

    def __init__(self, n_folds: int, placement_tolerance: float) -> None:
        """Deal into folds 1 to `n_folds`, as the frozen dealing did, with its tolerance."""
        self._folds = tuple(range(1, n_folds + 1))
        self._placement_tolerance = placement_tolerance

    def assign(self, frozen: pl.DataFrame, new: pl.DataFrame) -> pl.DataFrame:
        """The partition rows of the new messages, in the order of `new`.

        The rows have the columns of the message partitions. `frozen` is the message partitions
        of the frozen pool. `new` has `message_id`, `channel_id`, `language`, `dup_group_id` and
        the boolean `training_only`.
        """
        fixed = _channel_folds(frozen)
        tested = new.filter(~pl.col(TRAINING_ONLY))
        placed_channels = fixed | self._deal(frozen, tested, fixed)
        placed = tested.select(*MESSAGE_COLUMNS).with_columns(
            pl.col(Column.CHANNEL_ID)
            .replace_strict(placed_channels, return_dtype=pl.Int64)
            .alias(Column.FOLD),
            pl.lit(None, dtype=pl.String).alias(Column.LEFT_OUT_REASON),
        )
        training = (
            new.filter(pl.col(TRAINING_ONLY))
            .select(*MESSAGE_COLUMNS)
            .with_columns(
                pl.lit(None, dtype=pl.Int64).alias(Column.FOLD),
                pl.lit(LeftOutReason.TRAINING_ONLY.value).alias(Column.LEFT_OUT_REASON),
            )
        )
        rows = pl.concat([cut_groups(placed), training]).select(*PARTITION_COLUMNS)
        return new.select(Column.MESSAGE_ID).join(
            rows, on=Column.MESSAGE_ID, how="left", maintain_order="left"
        )

    def _deal(
        self, frozen: pl.DataFrame, tested: pl.DataFrame, fixed: dict[str, int]
    ) -> dict[str, int]:
        held = frozen.filter(pl.col(Column.FOLD).is_not_null())
        targets = fold_targets(
            pl.concat([held.select(Column.LANGUAGE), tested.select(Column.LANGUAGE)]), self._folds
        )
        dealer = ChannelDealer(self._folds, targets, self._placement_tolerance)
        in_known_channels = tested.filter(pl.col(Column.CHANNEL_ID).is_in(list(fixed)))
        dealer.preload(_held_counts(held))
        dealer.preload(
            _held_counts(
                in_known_channels.with_columns(
                    pl.col(Column.CHANNEL_ID)
                    .replace_strict(fixed, return_dtype=pl.Int64)
                    .alias(Column.FOLD)
                )
            )
        )
        sizes: dict[str, Counter[str]] = defaultdict(Counter)
        groups: dict[str, list[str]] = defaultdict(list)
        new_channels = tested.filter(~pl.col(Column.CHANNEL_ID).is_in(list(fixed)))
        for channel, language, group in new_channels.select(
            Column.CHANNEL_ID, Column.LANGUAGE, Column.DUP_GROUP_ID
        ).iter_rows():
            sizes[channel][language] += 1
            groups[channel].append(group)
        order = sorted(sizes, key=lambda name: (-sizes[name].total(), name))
        return {channel: dealer.place(sizes[channel], groups[channel]) for channel in order}


def _channel_folds(frozen: pl.DataFrame) -> dict[str, int]:
    placed = frozen.filter(pl.col(Column.FOLD).is_not_null()).select(Column.CHANNEL_ID, Column.FOLD)
    return dict(placed.unique().iter_rows())


def _held_counts(messages: pl.DataFrame) -> dict[tuple[str, int], int]:
    counts = messages.group_by(Column.LANGUAGE, Column.FOLD).len()
    return {
        (language, int(fold)): size
        for language, fold, size in counts.iter_rows()
        if fold is not None
    }
