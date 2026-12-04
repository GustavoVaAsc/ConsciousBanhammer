"""The pairing build: ruleset and channel folds, pairs with their roles, and their parents (D42)."""

from dataclasses import dataclass

import polars as pl

from banhammer.core.seeding import Seeder
from banhammer.pairing.channel_fold_assigner import MESSAGE_COLUMNS, ChannelFoldAssigner
from banhammer.pairing.constants import FOLD_STREAM, Column, LeftOutReason, Role
from banhammer.pairing.exclusions import MessageExclusions
from banhammer.pairing.fold_roles import expand_roles
from banhammer.pairing.manifest import PairingCounts, PairsManifest
from banhammer.pairing.pair_sampler import PairSampler
from banhammer.pairing.parent_context import ParentCounts, resolve_parents
from banhammer.pairing.ruleset_fold_assigner import RulesetFoldAssigner, RulesetInfo
from banhammer.pairing.settings import PairingBuildSettings

PAIRS_COLUMNS = (
    Column.PAIR_ID,
    Column.RULESET_ID,
    Column.MESSAGE_ID,
    Column.LANGUAGE,
    Column.FOLD,
    Column.ROLE,
    Column.RULESET_HELDOUT,
    Column.PARENT_MESSAGE_ID,
    Column.PARENT_CHANNEL_ID,
    Column.PARENT_TEXT,
    Column.CONTEXT_SOURCE,
)


@dataclass(frozen=True)
class PairingInputs:
    """What pairing reads: the rulesets, the message pool and the raw messages.

    `messages` holds `message_id`, `channel_id`, `parent_message_id`, `text`, `language` and
    `dup_group_id`; `raw` is scanned for the parents that are not in the pool.
    """

    rulesets: pl.DataFrame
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
    """Builds the pairs with folds from the S1 rulesets and the S2 message pool (D11, D16, D42)."""

    def __init__(self, settings: PairingBuildSettings, seed: int) -> None:
        """Draw from the streams of `seed`, which the manifest records."""
        self._settings = settings
        self._seeder = Seeder(seed)
        self._seed = seed

    def build(self, inputs: PairingInputs, exclusions: MessageExclusions) -> PairBuild:
        """Assign the folds, sample the pairs, give each its roles and attach each parent.

        The messages in `exclusions` are left out of the pool before the channels are dealt, so
        they take no share of a fold and no part in the cut of a duplicate group. Parents are
        context only, so an excluded message still serves as the parent of a reply.

        Raises:
            ExclusionCoverageError: `exclusions` does not name exactly the messages of the pool.
            PartitionError: The rulesets or the channels cannot fill the outer folds.
        """
        exclusions.require_covering(inputs.messages[Column.MESSAGE_ID])
        ruleset_partitions = self._assign_rulesets(inputs.rulesets)
        message_partitions = self._assign_messages(inputs, exclusions, ruleset_partitions)
        sampled = PairSampler(self._settings, self._seeder).sample(
            ruleset_partitions, message_partitions
        )
        context = resolve_parents(
            sampled[Column.MESSAGE_ID].unique(), inputs.messages, inputs.raw, message_partitions
        )
        pairs = (
            expand_roles(sampled, ruleset_partitions, self._settings.outer_folds)
            .join(context.frame, on=Column.MESSAGE_ID, how="left")
            .select(*PAIRS_COLUMNS)
        )
        counts = self._counts(
            ruleset_partitions, message_partitions, sampled, pairs, context.counts
        )
        return PairBuild(
            pairs,
            ruleset_partitions,
            message_partitions,
            PairsManifest(seed=self._seed, settings=self._settings, counts=counts),
        )

    def _assign_rulesets(self, rulesets: pl.DataFrame) -> pl.DataFrame:
        assigner = RulesetFoldAssigner(self._settings, self._seeder.numpy_generator(FOLD_STREAM))
        folds = assigner.assign(RulesetInfo.collect(rulesets))
        return (
            rulesets.select(Column.RULESET_ID, Column.LANGUAGE, Column.PLATFORM, Column.RULE_COUNT)
            .with_columns(
                pl.col(Column.RULESET_ID)
                .replace_strict(folds, return_dtype=pl.Int64)
                .alias(Column.FOLD)
            )
            .sort(Column.RULESET_ID)
        )

    def _assign_messages(
        self,
        inputs: PairingInputs,
        exclusions: MessageExclusions,
        ruleset_partitions: pl.DataFrame,
    ) -> pl.DataFrame:
        excluded = exclusions.is_excluded()
        placed = ChannelFoldAssigner(
            self._settings.outer_folds, self._settings.placement_tolerance
        ).assign(
            inputs.messages.filter(~excluded),
            ruleset_partitions[Column.LANGUAGE].unique().to_list(),
        )
        dropped = (
            inputs.messages.filter(excluded)
            .select(*MESSAGE_COLUMNS)
            .with_columns(
                pl.lit(None, dtype=pl.Int64).alias(Column.FOLD),
                pl.lit(LeftOutReason.COMMAND_ONLY.value).alias(Column.LEFT_OUT_REASON),
            )
        )
        return inputs.messages.select(Column.MESSAGE_ID).join(
            pl.concat([placed, dropped]), on=Column.MESSAGE_ID, how="left"
        )

    def _counts(
        self,
        ruleset_partitions: pl.DataFrame,
        message_partitions: pl.DataFrame,
        sampled: pl.DataFrame,
        pairs: pl.DataFrame,
        parents: ParentCounts,
    ) -> PairingCounts:
        per_ruleset = count_by_name(sampled, Column.RULESET_ID)
        by_role = {role: pairs.filter(pl.col(Column.ROLE) == role.value) for role in Role}
        return PairingCounts(
            rulesets_per_fold=count_by_fold(ruleset_partitions),
            held_out={
                fold: tuple(sorted(members[Column.RULESET_ID]))
                for (fold,), members in ruleset_partitions.partition_by(
                    Column.FOLD, as_dict=True
                ).items()
            },
            channels=message_partitions[Column.CHANNEL_ID].n_unique(),
            messages_per_fold=count_by_fold(message_partitions),
            left_out_group_cut=left_out(message_partitions, LeftOutReason.GROUP_CUT),
            left_out_command_only=left_out(message_partitions, LeftOutReason.COMMAND_ONLY),
            test_pairs_per_fold=count_by_fold(by_role[Role.TEST]),
            train_pairs_per_fold=count_by_fold(by_role[Role.TRAIN]),
            pairs_per_ruleset=per_ruleset,
            parents=parents,
        )


def tally(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    """The rows of `frame` with a value in `column`, counted by that value and sorted by it."""
    return frame.filter(pl.col(column).is_not_null()).group_by(column).len().sort(column)


def count_by_fold(frame: pl.DataFrame) -> dict[int, int]:
    """The rows of `frame` in each fold."""
    counts = tally(frame, Column.FOLD)
    return dict(zip(counts[Column.FOLD], counts["len"], strict=True))


def count_by_name(frame: pl.DataFrame, column: str) -> dict[str, int]:
    """The rows of `frame` for each value of `column`."""
    counts = tally(frame, column)
    return dict(zip(counts[column], counts["len"], strict=True))


def left_out(message_partitions: pl.DataFrame, reason: LeftOutReason) -> dict[str, int]:
    """The messages left out for `reason`, by language."""
    dropped = message_partitions.filter(pl.col(Column.LEFT_OUT_REASON) == reason.value)
    return count_by_name(dropped, Column.LANGUAGE)
