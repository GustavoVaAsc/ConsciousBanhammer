"""Assignment of the message pool to the outer folds, by channel (D11 steps 1 and 4, D38, D42).

A channel is the unit that moves: its messages are consecutive, so the parent of a reply sits in
the same fold. Channels are dealt, largest first, towards an equal share of each language in
every fold, because a fold's test set pairs every ruleset with the messages of its channels. A
channel that fits no fold goes to the one that can still take most of its messages, so a channel
of two languages lands where both have room while there is some. A channel goes to the fold that
already holds most of its duplicate groups when that fold stays within `placement_tolerance` of
its target, else to the fold with most room left. Duplicate groups that still straddle folds are
cut back to the part holding the most members, so no group is ever in two folds.

This departs from D11, which moves duplicate groups whole: the groups chain most of the pool
into one block (36,150 of 50,077 messages in the first pool), which no balanced split can hold.
"""

from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence

import polars as pl

from banhammer.pairing.constants import SIZE, Column, LeftOutReason
from banhammer.pairing.errors import PartitionError

MESSAGE_COLUMNS = (Column.MESSAGE_ID, Column.CHANNEL_ID, Column.LANGUAGE, Column.DUP_GROUP_ID)
KEPT = "kept"


class ChannelFoldAssigner:
    """Assigns every message to a fold, or to none with the reason it cannot be used."""

    def __init__(self, n_folds: int, placement_tolerance: float) -> None:
        """Deal into folds 1 to `n_folds`; ties between folds go to the earlier one."""
        self._folds = tuple(range(1, n_folds + 1))
        self._placement_tolerance = placement_tolerance

    def assign(self, messages: pl.DataFrame, languages: Collection[str]) -> pl.DataFrame:
        """Return the messages with `fold` and `left_out_reason` columns, in input order.

        `languages` are the languages that have rulesets. A message has no fold when its
        duplicate group has a larger part in another fold (`group_cut`).

        Raises:
            PartitionError: A fold gets no message of one of `languages`, so the rulesets of that
                language could not be paired in its test set.
        """
        pool = messages.select(*MESSAGE_COLUMNS)
        placement = self._place_channels(pool, fold_targets(pool, self._folds))
        placed = pool.with_columns(
            pl.col(Column.CHANNEL_ID)
            .replace_strict(placement, return_dtype=pl.Int64)
            .alias(Column.FOLD),
            pl.lit(None, dtype=pl.String).alias(Column.LEFT_OUT_REASON),
        )
        result = cut_groups(placed)
        _require_messages_in_every_fold(result, languages, self._folds)
        return result

    def _place_channels(
        self, pool: pl.DataFrame, targets: Mapping[tuple[str, int], float]
    ) -> dict[str, int]:
        sizes: dict[str, Counter[str]] = defaultdict(Counter)
        groups: dict[str, list[str]] = defaultdict(list)
        for channel, language, group in pool.select(
            Column.CHANNEL_ID, Column.LANGUAGE, Column.DUP_GROUP_ID
        ).iter_rows():
            sizes[channel][language] += 1
            groups[channel].append(group)
        dealer = ChannelDealer(self._folds, targets, self._placement_tolerance)
        order = sorted(sizes, key=lambda name: (-sizes[name].total(), name))
        return {channel: dealer.place(sizes[channel], groups[channel]) for channel in order}


class ChannelDealer:
    """Places channels one by one, remembering what each fold already holds.

    `preload` tells it what folds hold before the first channel is placed, so a later dealing
    (D44) fills only the room that an earlier one left.
    """

    def __init__(
        self, folds: Sequence[int], targets: Mapping[tuple[str, int], float], tolerance: float
    ) -> None:
        self._folds = tuple(folds)
        self._targets = targets
        self._tolerance = tolerance
        self._placed: Counter[tuple[str, int]] = Counter()
        self._groups_held: Counter[tuple[str, int]] = Counter()

    def preload(self, held: Mapping[tuple[str, int], int]) -> None:
        """Count `held` messages, keyed by language and fold, as already placed."""
        self._placed.update(held)

    def place(self, sizes: Counter[str], groups: Sequence[str]) -> int:
        """The fold that takes a channel with `sizes` messages per language and these groups."""
        fold = self._choose(sizes, groups)
        for language, size in sizes.items():
            self._placed[language, fold] += size
        for group in set(groups):
            self._groups_held[group, fold] += 1
        return fold

    def _choose(self, sizes: Counter[str], groups: Sequence[str]) -> int:
        def affinity(fold: int) -> int:
            return sum(self._groups_held[group, fold] > 0 for group in groups)

        def preference(fold: int) -> tuple[int, float, int]:
            return (affinity(fold), self._room(fold, sizes), -fold)

        fitting = [fold for fold in self._folds if self._fits(fold, sizes)]
        best = max(fitting, key=preference, default=None)
        if best is not None and affinity(best) > 0:
            return best
        return max(
            self._folds,
            key=lambda fold: (self._served(fold, sizes), self._room(fold, sizes), -fold),
        )

    def _fits(self, fold: int, sizes: Counter[str]) -> bool:
        return all(
            self._targets.get((language, fold), 0.0) > 0
            and self._placed[language, fold] + size
            <= self._targets[language, fold] * (1 + self._tolerance)
            for language, size in sizes.items()
        )

    def _served(self, fold: int, sizes: Counter[str]) -> int:
        """The messages of the channel that `fold` can still take, in languages it has room for."""
        return sum(
            size
            for language, size in sizes.items()
            if self._placed[language, fold] < self._targets.get((language, fold), 0.0)
        )

    def _room(self, fold: int, sizes: Counter[str]) -> float:
        return sum(
            self._targets.get((language, fold), 0.0) - self._placed[language, fold]
            for language in sizes
        )


def cut_groups(placed: pl.DataFrame) -> pl.DataFrame:
    """Cut a duplicate group that is in several folds back to the fold holding most of it.

    The members in the other folds lose their fold and get the reason `group_cut`.
    """
    kept = (
        placed.filter(pl.col(Column.FOLD).is_not_null())
        .group_by(Column.DUP_GROUP_ID, Column.FOLD)
        .len()
        .sort(SIZE, Column.FOLD, descending=[True, False])
        .group_by(Column.DUP_GROUP_ID, maintain_order=True)
        .first()
        .select(Column.DUP_GROUP_ID, pl.col(Column.FOLD).alias(KEPT))
    )
    cut = pl.col(Column.FOLD).is_not_null() & (pl.col(Column.FOLD) != pl.col(KEPT))
    return (
        placed.join(kept, on=Column.DUP_GROUP_ID, how="left")
        .with_columns(
            pl.when(cut)
            .then(pl.lit(LeftOutReason.GROUP_CUT.value))
            .otherwise(pl.col(Column.LEFT_OUT_REASON))
            .alias(Column.LEFT_OUT_REASON),
            pl.when(cut).then(None).otherwise(pl.col(Column.FOLD)).alias(Column.FOLD),
        )
        .select(*MESSAGE_COLUMNS, Column.FOLD, Column.LEFT_OUT_REASON)
    )


def fold_targets(pool: pl.DataFrame, folds: Sequence[int]) -> dict[tuple[str, int], float]:
    """The messages each language should have in each fold: an equal share of its total."""
    totals = Counter(pool[Column.LANGUAGE].to_list())
    return {
        (language, fold): totals[language] / len(folds) for language in totals for fold in folds
    }


def _require_messages_in_every_fold(
    result: pl.DataFrame, languages: Collection[str], folds: Sequence[int]
) -> None:
    served = set(
        result.filter(pl.col(Column.FOLD).is_not_null())
        .select(Column.LANGUAGE, Column.FOLD)
        .unique()
        .iter_rows()
    )
    starved = sorted(
        f"{language}/{fold}"
        for language in languages
        for fold in folds
        if (language, fold) not in served
    )
    if starved:
        message = f"no message was assigned to the language and fold: {', '.join(starved)}"
        raise PartitionError(message)
