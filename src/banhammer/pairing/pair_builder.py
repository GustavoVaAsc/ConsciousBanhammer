"""The pairing build: held-out rulesets and folds, message partitions, pairs and their parents."""

from dataclasses import dataclass

import polars as pl

from banhammer.core.seeding import Seeder
from banhammer.pairing.constants import HOLDOUT_STREAM, TEST_PARTITION, Column, LeftOutReason
from banhammer.pairing.exclusions import MessageExclusions
from banhammer.pairing.manifest import PairingCounts, PairsManifest
from banhammer.pairing.message_partitioner import MESSAGE_COLUMNS, MessagePartitioner
from banhammer.pairing.pair_sampler import PairSampler
from banhammer.pairing.parent_context import ParentCounts, resolve_parents
from banhammer.pairing.ruleset_partitioner import (
    RulesetAssignment,
    RulesetInfo,
    RulesetPartitioner,
    partition_names,
)
from banhammer.pairing.settings import PairingBuildSettings

PAIRS_COLUMNS = (
    Column.PAIR_ID,
    Column.RULESET_ID,
    Column.MESSAGE_ID,
    Column.LANGUAGE,
    Column.PARTITION,
    Column.PARENT_MESSAGE_ID,
    Column.PARENT_CHANNEL_ID,
    Column.PARENT_TEXT,
    Column.CONTEXT_SOURCE,
)


@dataclass(frozen=True)
class PairingInputs:
    """What pairing reads: the rulesets and their clusters, the message pool and the raw messages.

    `messages` holds `message_id`, `channel_id`, `parent_message_id`, `text`, `language` and
    `dup_group_id`; `raw` is scanned for the parents that are not in the pool.
    """

    rulesets: pl.DataFrame
    clusters: pl.DataFrame
    messages: pl.DataFrame
    raw: pl.LazyFrame


@dataclass(frozen=True)
class PairBuild:
    """The three tables and the manifest one pairing build produces."""

    pairs: pl.DataFrame
    ruleset_partitions: pl.DataFrame
    message_partitions: pl.DataFrame
    manifest: PairsManifest


class PairBuilder:
    """Builds the pairs with folds from the S1 rulesets and the S2 message pool (D11, D16)."""

    def __init__(self, settings: PairingBuildSettings, seed: int) -> None:
        """Draw from the streams of `seed`, which the manifest records."""
        self._settings = settings
        self._seeder = Seeder(seed)
        self._seed = seed

    def build(self, inputs: PairingInputs, exclusions: MessageExclusions) -> PairBuild:
        """Assign the partitions, sample the pairs and attach each message's parent.

        The messages in `exclusions` are left out of the pool before the channels are dealt, so
        they take no share of a partition and no part in the cut of a duplicate group. Parents
        are context only, so an excluded message still serves as the parent of a reply.

        Raises:
            ExclusionCoverageError: `exclusions` does not name exactly the messages of the pool.
            PartitionError: The rulesets cannot fill the folds or the hold-out.
        """
        exclusions.require_covering(inputs.messages[Column.MESSAGE_ID])
        assignment = self._assign_rulesets(inputs)
        ruleset_partitions = _ruleset_partitions(inputs.rulesets, assignment)
        message_partitions = self._assign_messages(inputs, exclusions, ruleset_partitions)
        sampled = PairSampler(self._settings.messages_per_ruleset, self._seeder).sample(
            ruleset_partitions, message_partitions
        )
        context = resolve_parents(
            sampled[Column.MESSAGE_ID].unique(), inputs.messages, inputs.raw, message_partitions
        )
        pairs = (
            sampled.join(context.frame, on=Column.MESSAGE_ID, how="left")
            .select(*PAIRS_COLUMNS)
            .sort(Column.RULESET_ID, Column.MESSAGE_ID)
        )
        counts = self._counts(
            assignment, ruleset_partitions, message_partitions, pairs, context.counts
        )
        return PairBuild(
            pairs,
            ruleset_partitions,
            message_partitions,
            PairsManifest(seed=self._seed, settings=self._settings, counts=counts),
        )

    def _assign_messages(
        self,
        inputs: PairingInputs,
        exclusions: MessageExclusions,
        ruleset_partitions: pl.DataFrame,
    ) -> pl.DataFrame:
        excluded = exclusions.is_excluded()
        placed = MessagePartitioner(
            partition_names(self._settings.n_folds), self._settings.placement_tolerance
        ).assign(inputs.messages.filter(~excluded), ruleset_partitions)
        dropped = (
            inputs.messages.filter(excluded)
            .select(*MESSAGE_COLUMNS)
            .with_columns(
                pl.lit(None, dtype=pl.String).alias(Column.PARTITION),
                pl.lit(LeftOutReason.COMMAND_ONLY.value).alias(Column.LEFT_OUT_REASON),
            )
        )
        return inputs.messages.select(Column.MESSAGE_ID).join(
            pl.concat([placed, dropped]), on=Column.MESSAGE_ID, how="left"
        )

    def _assign_rulesets(self, inputs: PairingInputs) -> RulesetAssignment:
        partitioner = RulesetPartitioner(
            self._settings, self._seeder.numpy_generator(HOLDOUT_STREAM)
        )
        return partitioner.assign(RulesetInfo.collect(inputs.rulesets, inputs.clusters))

    def _counts(
        self,
        assignment: RulesetAssignment,
        ruleset_partitions: pl.DataFrame,
        message_partitions: pl.DataFrame,
        pairs: pl.DataFrame,
        parents: ParentCounts,
    ) -> PairingCounts:
        per_ruleset = _count_by(pairs, Column.RULESET_ID)
        return PairingCounts(
            rulesets_per_partition=_count_by(ruleset_partitions, Column.PARTITION),
            held_out=tuple(
                sorted(
                    name for name, part in assignment.partitions.items() if part == TEST_PARTITION
                )
            ),
            holdout_swaps=assignment.swaps,
            holdout_without_new_cluster=assignment.without_new_cluster,
            channels=message_partitions[Column.CHANNEL_ID].n_unique(),
            messages_per_partition=_count_by(message_partitions, Column.PARTITION),
            left_out_no_ruleset=_left_out(message_partitions, LeftOutReason.NO_RULESET),
            left_out_group_cut=_left_out(message_partitions, LeftOutReason.GROUP_CUT),
            left_out_command_only=_left_out(message_partitions, LeftOutReason.COMMAND_ONLY),
            pairs_per_partition=_count_by(pairs, Column.PARTITION),
            pairs_per_ruleset=per_ruleset,
            pair_shortfall={
                name: self._settings.messages_per_ruleset - per_ruleset.get(name, 0)
                for name in ruleset_partitions[Column.RULESET_ID]
                if per_ruleset.get(name, 0) < self._settings.messages_per_ruleset
            },
            parents=parents,
        )


def _ruleset_partitions(rulesets: pl.DataFrame, assignment: RulesetAssignment) -> pl.DataFrame:
    return (
        rulesets.select(Column.RULESET_ID, Column.LANGUAGE, Column.PLATFORM, Column.RULE_COUNT)
        .with_columns(
            pl.col(Column.RULESET_ID).replace_strict(assignment.partitions).alias(Column.PARTITION)
        )
        .sort(Column.RULESET_ID)
    )


def _count_by(frame: pl.DataFrame, column: str) -> dict[str, int]:
    counts = frame.filter(pl.col(column).is_not_null()).group_by(column).len().sort(column)
    return dict(zip(counts[column], counts["len"], strict=True))


def _left_out(message_partitions: pl.DataFrame, reason: LeftOutReason) -> dict[str, int]:
    left_out = message_partitions.filter(pl.col(Column.LEFT_OUT_REASON) == reason.value)
    return _count_by(left_out, Column.LANGUAGE)
