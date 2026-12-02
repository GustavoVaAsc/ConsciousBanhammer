"""The split invariants of D28, checked on the pairing artifacts.

Each invariant is a cross-table property that a pandera schema cannot express: leakage of a
message, duplicate group, channel or held-out ruleset across partitions, and the shape of the
folds. Channels, duplicate groups and languages are read from the S1 and S2 sources, never from
the copies the pairing tables carry, and one invariant compares the copies with the sources. A
check returns one line per kind of violation, naming counts and a few ids, never text (H12). The
blocking suite (`tests/stages/test_split_invariants.py`) runs each check on the real artifacts.

The held-out check recomputes the clusters from the written tables, independently of the
partitioner's own repair.
"""

from collections.abc import Callable

import polars as pl

from banhammer.pairing.constants import TEST_PARTITION, Column, Invariant, LeftOutReason
from banhammer.pairing.fold_shape import FoldShape
from banhammer.pairing.invariant_artifacts import (
    MESSAGE_PARTITION,
    RULESET_LANGUAGE,
    RULESET_PARTITION,
    SOURCE_CHANNEL,
    SOURCE_GROUP,
    SOURCE_LANGUAGE,
    PairingArtifacts,
)
from banhammer.pairing.settings import InvariantSettings
from banhammer.pairing.violation_lines import describe, found, in_several_partitions

CHANNEL_PARTITION = "channel_partition"
PARENT_REASON = "parent_reason"
COPY = "_copy"


class SplitInvariantChecker:
    """Runs the split invariants on a set of artifacts."""

    def __init__(self, artifacts: PairingArtifacts, settings: InvariantSettings) -> None:
        """Check `artifacts` against the plan and tolerances in `settings`."""
        self._artifacts = artifacts
        shape = FoldShape(artifacts, settings)
        self._checks: dict[Invariant, Callable[[], tuple[str, ...]]] = {
            Invariant.PAIRS_REFERENCE_EXISTING_ROWS: self._pairs_reference_existing_rows,
            Invariant.MESSAGE_PARTITIONS_MATCH_THE_MESSAGES: self._message_copies_match,
            Invariant.RULESET_PARTITIONS_MATCH_THE_RULESETS: self._ruleset_copies_match,
            Invariant.PAIRS_FOLLOW_LANGUAGE: self._pairs_follow_language,
            Invariant.PAIRS_FOLLOW_PARTITION: self._pairs_follow_partition,
            Invariant.NO_MESSAGE_IN_TWO_PARTITIONS: self._no_message_in_two_partitions,
            Invariant.NO_DUPLICATE_GROUP_STRADDLES: self._no_duplicate_group_straddles,
            Invariant.NO_CHANNEL_STRADDLES: self._no_channel_straddles,
            Invariant.NO_DUPLICATE_GROUP_TWICE_IN_A_RULESET: self._no_group_twice_in_a_ruleset,
            Invariant.TEST_HOLDS_THE_HELD_OUT_RULESETS: self._test_holds_the_held_out_rulesets,
            Invariant.HELD_OUT_COUNTS: shape.held_out_counts,
            Invariant.HELD_OUT_HAS_A_NEW_CLUSTER: self._held_out_has_a_new_cluster,
            Invariant.FOLD_COUNT: shape.fold_count,
            Invariant.EVERY_RULESET_HAS_PAIRS: self._every_ruleset_has_pairs,
            Invariant.FOLDS_ARE_BALANCED: shape.balanced,
            Invariant.HELD_OUT_LANGUAGE_SHARE: shape.language_share,
            Invariant.BELOW_QUOTA_IS_REPORTED: shape.quota_reported,
            Invariant.PARENT_STAYS_IN_PARTITION: self._parent_stays_in_partition,
            Invariant.NO_PAIR_IS_A_COMMAND_ONLY_MESSAGE: self._no_pair_is_command_only,
        }

    def violations(self, invariant: Invariant) -> tuple[str, ...]:
        """The violations of `invariant`: an empty tuple when the artifacts satisfy it.

        Raises:
            KeyError: `invariant` is not one of the checked invariants.
        """
        return self._checks[invariant]()

    def _pairs_reference_existing_rows(self) -> tuple[str, ...]:
        artifacts = self._artifacts
        pairs = artifacts.pairs
        return found(
            describe(
                "pair(s) reference messages absent from the messages boundary",
                pairs.join(artifacts.messages, on=Column.MESSAGE_ID, how="anti")[Column.MESSAGE_ID],
            ),
            describe(
                "pair(s) reference rulesets absent from the rules artifacts",
                pairs.join(artifacts.rulesets, on=Column.RULESET_ID, how="anti")[Column.RULESET_ID],
            ),
            describe(
                "pair(s) reference messages the message partitions do not list",
                pairs.join(artifacts.message_partitions, on=Column.MESSAGE_ID, how="anti")[
                    Column.MESSAGE_ID
                ],
            ),
            describe(
                "pair(s) reference rulesets the ruleset partitions do not list",
                pairs.join(artifacts.ruleset_partitions, on=Column.RULESET_ID, how="anti")[
                    Column.RULESET_ID
                ],
            ),
        )

    def _message_copies_match(self) -> tuple[str, ...]:
        copies = self._artifacts.message_partitions
        sources = self._artifacts.messages
        columns = (Column.CHANNEL_ID, Column.DUP_GROUP_ID, Column.LANGUAGE)
        joined = sources.join(copies, on=Column.MESSAGE_ID, suffix=COPY)
        return found(
            describe(
                "message(s) missing from the message partitions",
                sources.join(copies, on=Column.MESSAGE_ID, how="anti")[Column.MESSAGE_ID],
            ),
            describe(
                "message partition row(s) for messages absent from the messages boundary",
                copies.join(sources, on=Column.MESSAGE_ID, how="anti")[Column.MESSAGE_ID],
            ),
            *(
                describe(
                    f"message(s) whose {column} in the message partitions differs from the source",
                    joined.filter(pl.col(column) != pl.col(f"{column}{COPY}"))[Column.MESSAGE_ID],
                )
                for column in columns
            ),
        )

    def _ruleset_copies_match(self) -> tuple[str, ...]:
        copies = self._artifacts.ruleset_partitions
        sources = self._artifacts.rulesets
        columns = (Column.LANGUAGE, Column.PLATFORM, Column.RULE_COUNT)
        joined = sources.join(copies, on=Column.RULESET_ID, suffix=COPY)
        return found(
            describe(
                "ruleset(s) missing from the ruleset partitions",
                sources.join(copies, on=Column.RULESET_ID, how="anti")[Column.RULESET_ID],
            ),
            describe(
                "ruleset partition row(s) for rulesets absent from the rules artifacts",
                copies.join(sources, on=Column.RULESET_ID, how="anti")[Column.RULESET_ID],
            ),
            *(
                describe(
                    f"ruleset(s) whose {column} in the ruleset partitions differs from the source",
                    joined.filter(pl.col(column) != pl.col(f"{column}{COPY}"))[Column.RULESET_ID],
                )
                for column in columns
            ),
        )

    def _pairs_follow_language(self) -> tuple[str, ...]:
        joined = self._artifacts.pairs_with_sources()
        pair_language = pl.col(Column.LANGUAGE)
        return found(
            describe(
                "pair(s) whose language differs from the language of their ruleset",
                joined.filter(pair_language != pl.col(RULESET_LANGUAGE))[Column.PAIR_ID],
            ),
            describe(
                "pair(s) whose language differs from the language of their message",
                joined.filter(pair_language != pl.col(SOURCE_LANGUAGE))[Column.PAIR_ID],
            ),
        )

    def _pairs_follow_partition(self) -> tuple[str, ...]:
        joined = self._artifacts.pairs_with_partitions()
        pair_partition = pl.col(Column.PARTITION)
        return found(
            describe(
                "pair(s) outside the partition of their ruleset",
                joined.filter(pair_partition != pl.col(RULESET_PARTITION))[Column.PAIR_ID],
            ),
            describe(
                "pair(s) whose message was assigned to another partition",
                joined.filter(pair_partition.ne_missing(pl.col(MESSAGE_PARTITION)))[Column.PAIR_ID],
            ),
        )

    def _no_message_in_two_partitions(self) -> tuple[str, ...]:
        return found(
            describe(
                "message(s) paired in more than one partition",
                in_several_partitions(self._artifacts.pairs, Column.MESSAGE_ID),
            )
        )

    def _no_duplicate_group_straddles(self) -> tuple[str, ...]:
        return found(
            describe(
                "duplicate group(s) with members in more than one partition",
                in_several_partitions(
                    self._artifacts.assigned_source_messages(), Column.DUP_GROUP_ID
                ),
            )
        )

    def _no_channel_straddles(self) -> tuple[str, ...]:
        return found(
            describe(
                "channel(s) with messages in more than one partition",
                in_several_partitions(
                    self._artifacts.assigned_source_messages(), Column.CHANNEL_ID
                ),
            )
        )

    def _no_group_twice_in_a_ruleset(self) -> tuple[str, ...]:
        twice = (
            self._artifacts.pairs_with_sources()
            .group_by(Column.RULESET_ID, SOURCE_GROUP)
            .len()
            .filter(pl.col("len") > 1)
        )
        return found(
            describe(
                "(ruleset, duplicate group) combination(s) paired more than once",
                twice[Column.RULESET_ID] + "/" + twice[SOURCE_GROUP],
            )
        )

    def _test_holds_the_held_out_rulesets(self) -> tuple[str, ...]:
        joined = self._artifacts.pairs_with_partitions()
        in_test = pl.col(Column.PARTITION) == TEST_PARTITION
        held_out = pl.col(RULESET_PARTITION) == TEST_PARTITION
        return found(
            describe(
                "pair(s) of held-out rulesets outside the test partition",
                joined.filter(held_out & ~in_test)[Column.RULESET_ID],
            ),
            describe(
                "pair(s) of training rulesets in the test partition",
                joined.filter(~held_out & in_test)[Column.RULESET_ID],
            ),
        )

    def _held_out_has_a_new_cluster(self) -> tuple[str, ...]:
        clusters = self._artifacts.clusters.join(
            self._artifacts.ruleset_partitions.select(Column.RULESET_ID, Column.PARTITION),
            on=Column.RULESET_ID,
        )
        in_training = clusters.filter(pl.col(Column.PARTITION) != TEST_PARTITION)[Column.CLUSTER_ID]
        held_out = clusters.filter(pl.col(Column.PARTITION) == TEST_PARTITION)
        novel = held_out.filter(~pl.col(Column.CLUSTER_ID).is_in(in_training.implode()))
        held_out_ids = self._artifacts.ruleset_partitions.filter(
            pl.col(Column.PARTITION) == TEST_PARTITION
        )[Column.RULESET_ID]
        without = held_out_ids.filter(~held_out_ids.is_in(novel[Column.RULESET_ID].implode()))
        return found(describe("held-out ruleset(s) with no cluster absent from training", without))

    def _every_ruleset_has_pairs(self) -> tuple[str, ...]:
        paired = self._artifacts.pairs[Column.RULESET_ID]
        unpaired = self._artifacts.ruleset_partitions.filter(
            ~pl.col(Column.RULESET_ID).is_in(paired.implode())
        )
        return found(describe("ruleset(s) without any pair", unpaired[Column.RULESET_ID]))

    def _no_pair_is_command_only(self) -> tuple[str, ...]:
        artifacts = self._artifacts
        exclusions = artifacts.exclusions
        pool_ids = artifacts.messages[Column.MESSAGE_ID]
        partitions = artifacts.message_partitions
        reason = pl.col(Column.LEFT_OUT_REASON)
        command_only = LeftOutReason.COMMAND_ONLY.value
        excluded = exclusions.is_excluded()
        return found(
            describe(
                "pair(s) whose message was classed command_only",
                artifacts.pairs.filter(excluded)[Column.PAIR_ID],
            ),
            describe(
                "message(s) of the messages boundary without a command flag",
                pl.Series(sorted(exclusions.unjudged(pool_ids)), dtype=pl.String),
            ),
            describe(
                "command flag(s) for messages absent from the messages boundary",
                pl.Series(sorted(exclusions.stray(pool_ids)), dtype=pl.String),
            ),
            describe(
                "command_only message(s) the message partitions do not leave out as command_only",
                partitions.filter(excluded & reason.ne_missing(command_only))[Column.MESSAGE_ID],
            ),
            describe(
                "message(s) left out as command_only that the command flags do not exclude",
                partitions.filter(~excluded & reason.eq_missing(command_only))[Column.MESSAGE_ID],
            ),
        )

    def _parent_stays_in_partition(self) -> tuple[str, ...]:
        artifacts = self._artifacts
        linked = artifacts.pairs_with_sources().filter(
            pl.col(Column.PARENT_MESSAGE_ID).is_not_null()
        )
        channel_partitions = (
            artifacts.assigned_source_messages()
            .select(Column.CHANNEL_ID, pl.col(Column.PARTITION).alias(CHANNEL_PARTITION))
            .unique()
        )
        parents = artifacts.message_partitions.select(
            pl.col(Column.MESSAGE_ID).alias(Column.PARENT_MESSAGE_ID),
            pl.col(Column.PARTITION).alias(MESSAGE_PARTITION),
            pl.col(Column.LEFT_OUT_REASON).alias(PARENT_REASON),
        )
        pool_parents = linked.join(parents, on=Column.PARENT_MESSAGE_ID)
        return found(
            describe(
                "pair(s) whose parent is in another channel than the message",
                linked.filter(pl.col(Column.PARENT_CHANNEL_ID) != pl.col(SOURCE_CHANNEL))[
                    Column.PAIR_ID
                ],
            ),
            describe(
                "pair(s) whose parent channel is in another partition",
                linked.join(
                    channel_partitions,
                    left_on=Column.PARENT_CHANNEL_ID,
                    right_on=Column.CHANNEL_ID,
                ).filter(pl.col(CHANNEL_PARTITION) != pl.col(Column.PARTITION))[Column.PAIR_ID],
            ),
            describe(
                "pair(s) whose parent message is in another partition",
                pool_parents.filter(
                    pl.col(MESSAGE_PARTITION).is_not_null()
                    & (pl.col(MESSAGE_PARTITION) != pl.col(Column.PARTITION))
                )[Column.PAIR_ID],
            ),
            describe(
                "pair(s) whose parent message was cut out of its duplicate group",
                pool_parents.filter(pl.col(PARENT_REASON) == LeftOutReason.GROUP_CUT.value)[
                    Column.PAIR_ID
                ],
            ),
        )
