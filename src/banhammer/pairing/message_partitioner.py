"""Assignment of the message pool to partitions, by channel (D11, steps 1 and 4).

A channel is the unit that moves: its messages are consecutive, so the parent of a reply sits in
the same partition. Channels are dealt, largest first, towards a target per language and
partition, the language's messages divided in proportion to the number of rulesets of that
language in each partition. A channel that fits no partition goes to the one that can still take
most of its messages, so a channel of two languages lands where both have rulesets while there is
room. A channel goes to the partition that already holds most of its
duplicate groups when that partition stays within `placement_tolerance` of its target, else to
the partition with most room left. Duplicate groups that still straddle partitions are cut back
to the part holding the most members, so no group is ever in two partitions.

This departs from D11, which moves duplicate groups whole: the groups chain most of the pool
into one block (36,150 of 50,077 messages in the first pool), which no balanced split can hold.
"""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

import polars as pl

from banhammer.pairing.constants import Column, LeftOutReason
from banhammer.pairing.errors import PartitionError

MESSAGE_COLUMNS = (Column.MESSAGE_ID, Column.CHANNEL_ID, Column.LANGUAGE, Column.DUP_GROUP_ID)
RANK = "rank"
KEPT = "kept"
SERVED = "served"


class MessagePartitioner:
    """Assigns every message to a partition, or to none with the reason it cannot be used."""

    def __init__(self, partition_names: Sequence[str], placement_tolerance: float) -> None:
        """Use `partition_names` in order; ties between partitions go to the earlier one."""
        self._names = tuple(partition_names)
        self._placement_tolerance = placement_tolerance

    def assign(self, messages: pl.DataFrame, rulesets: pl.DataFrame) -> pl.DataFrame:
        """Return the messages with `partition` and `left_out_reason` columns, in input order.

        `rulesets` holds the partition and language of every ruleset. A message has no partition
        when its partition has no ruleset of its language (`no_ruleset`), or when its duplicate
        group has a larger part in another partition (`group_cut`).

        Raises:
            PartitionError: A partition that holds rulesets of a language gets no message of that
                language, so those rulesets could not be paired.
        """
        pool = messages.select(*MESSAGE_COLUMNS)
        placement = self._place_channels(pool, _targets(pool, rulesets, self._names))
        placed = pool.with_columns(
            pl.col(Column.CHANNEL_ID).replace_strict(placement).alias(Column.PARTITION),
            pl.lit(None, dtype=pl.String).alias(Column.LEFT_OUT_REASON),
        )
        result = self._cut_groups(_without_ruleset(placed, rulesets))
        _require_messages_for_every_ruleset(result, rulesets)
        return result

    def _place_channels(
        self, pool: pl.DataFrame, targets: Mapping[tuple[str, str], float]
    ) -> dict[str, str]:
        sizes: dict[str, Counter[str]] = defaultdict(Counter)
        groups: dict[str, list[str]] = defaultdict(list)
        for channel, language, group in pool.select(
            Column.CHANNEL_ID, Column.LANGUAGE, Column.DUP_GROUP_ID
        ).iter_rows():
            sizes[channel][language] += 1
            groups[channel].append(group)
        dealer = _ChannelDealer(self._names, targets, self._placement_tolerance)
        order = sorted(sizes, key=lambda name: (-sizes[name].total(), name))
        return {channel: dealer.place(sizes[channel], groups[channel]) for channel in order}

    def _cut_groups(self, placed: pl.DataFrame) -> pl.DataFrame:
        order = {name: index for index, name in enumerate(self._names)}
        kept = (
            placed.filter(pl.col(Column.PARTITION).is_not_null())
            .group_by(Column.DUP_GROUP_ID, Column.PARTITION)
            .len()
            .with_columns(pl.col(Column.PARTITION).replace_strict(order).alias(RANK))
            .sort("len", RANK, descending=[True, False])
            .group_by(Column.DUP_GROUP_ID, maintain_order=True)
            .first()
            .select(Column.DUP_GROUP_ID, pl.col(Column.PARTITION).alias(KEPT))
        )
        cut = pl.col(Column.PARTITION).is_not_null() & (pl.col(Column.PARTITION) != pl.col(KEPT))
        return (
            placed.join(kept, on=Column.DUP_GROUP_ID, how="left")
            .with_columns(
                pl.when(cut)
                .then(pl.lit(LeftOutReason.GROUP_CUT.value))
                .otherwise(pl.col(Column.LEFT_OUT_REASON))
                .alias(Column.LEFT_OUT_REASON),
                pl.when(cut).then(None).otherwise(pl.col(Column.PARTITION)).alias(Column.PARTITION),
            )
            .select(*MESSAGE_COLUMNS, Column.PARTITION, Column.LEFT_OUT_REASON)
        )


class _ChannelDealer:
    """Places channels one by one, remembering what each partition already holds."""

    def __init__(
        self, names: Sequence[str], targets: Mapping[tuple[str, str], float], tolerance: float
    ) -> None:
        self._names = tuple(names)
        self._targets = targets
        self._tolerance = tolerance
        self._placed: Counter[tuple[str, str]] = Counter()
        self._groups_held: Counter[tuple[str, str]] = Counter()

    def place(self, sizes: Counter[str], groups: Sequence[str]) -> str:
        name = self._choose(sizes, groups)
        for language, size in sizes.items():
            self._placed[language, name] += size
        for group in set(groups):
            self._groups_held[group, name] += 1
        return name

    def _choose(self, sizes: Counter[str], groups: Sequence[str]) -> str:
        def affinity(name: str) -> int:
            return sum(self._groups_held[group, name] > 0 for group in groups)

        def preference(name: str) -> tuple[int, float, int]:
            return (affinity(name), self._room(name, sizes), -self._names.index(name))

        fitting = [name for name in self._names if self._fits(name, sizes)]
        best = max(fitting, key=preference, default=None)
        if best is not None and affinity(best) > 0:
            return best
        return max(
            self._names,
            key=lambda name: (
                self._served(name, sizes),
                self._room(name, sizes),
                -self._names.index(name),
            ),
        )

    def _fits(self, name: str, sizes: Counter[str]) -> bool:
        return all(
            self._targets.get((language, name), 0.0) > 0
            and self._placed[language, name] + size
            <= self._targets[language, name] * (1 + self._tolerance)
            for language, size in sizes.items()
        )

    def _served(self, name: str, sizes: Counter[str]) -> int:
        """The messages of the channel that `name` can still take, in languages it has room for."""
        return sum(
            size
            for language, size in sizes.items()
            if self._placed[language, name] < self._targets.get((language, name), 0.0)
        )

    def _room(self, name: str, sizes: Counter[str]) -> float:
        return sum(
            self._targets.get((language, name), 0.0) - self._placed[language, name]
            for language in sizes
        )


def _targets(
    pool: pl.DataFrame, rulesets: pl.DataFrame, names: Sequence[str]
) -> dict[tuple[str, str], float]:
    totals = Counter(pool[Column.LANGUAGE].to_list())
    per_partition = Counter(
        zip(rulesets[Column.LANGUAGE].to_list(), rulesets[Column.PARTITION].to_list(), strict=True)
    )
    per_language = Counter(rulesets[Column.LANGUAGE].to_list())
    return {
        (language, name): totals[language] * per_partition[language, name] / per_language[language]
        for language in totals
        for name in names
        if per_language[language]
    }


def _without_ruleset(placed: pl.DataFrame, rulesets: pl.DataFrame) -> pl.DataFrame:
    served = (
        rulesets.select(Column.LANGUAGE, Column.PARTITION)
        .unique()
        .with_columns(pl.lit(value=True).alias(SERVED))
    )
    unserved = pl.col(SERVED).is_null()
    return (
        placed.join(served, on=[Column.LANGUAGE, Column.PARTITION], how="left")
        .with_columns(
            pl.when(unserved)
            .then(None)
            .otherwise(pl.col(Column.PARTITION))
            .alias(Column.PARTITION),
            pl.when(unserved)
            .then(pl.lit(LeftOutReason.NO_RULESET.value))
            .alias(Column.LEFT_OUT_REASON),
        )
        .select(*MESSAGE_COLUMNS, Column.PARTITION, Column.LEFT_OUT_REASON)
    )


def _require_messages_for_every_ruleset(result: pl.DataFrame, rulesets: pl.DataFrame) -> None:
    served = set(
        result.filter(pl.col(Column.PARTITION).is_not_null())
        .select(Column.LANGUAGE, Column.PARTITION)
        .unique()
        .iter_rows()
    )
    starved = sorted(
        {
            f"{language}/{partition}"
            for language, partition in rulesets.select(
                Column.LANGUAGE, Column.PARTITION
            ).iter_rows()
            if (language, partition) not in served
        }
    )
    if starved:
        message = f"no message was assigned to partition(s) holding rulesets: {', '.join(starved)}"
        raise PartitionError(message)
