"""The split invariants of D28 and D42, checked on the pairing artifacts.

Each invariant is a cross-table property that a pandera schema cannot express: leakage of a
message, duplicate group, channel or held-out ruleset between the test and the training set of a
fold, and the shape of the folds. Channels, duplicate groups and languages are read from the S1
and S2 sources, never from the copies the pairing tables carry, and one invariant compares the
copies with the sources. A check returns one line per kind of violation, naming counts and a few
ids, never text (H12). The blocking suite (`tests/stages/test_split_invariants.py`) runs each
check on the real artifacts.

The invariant that each held-out ruleset has a canonical cluster absent from training (D38) is
not a split invariant any more: with every ruleset held out once, it is the evaluation slice
`cluster_novelty` (D42).
"""

from collections.abc import Callable

import polars as pl

from banhammer.pairing.constants import (
    MESSAGE_FOLD,
    PARENT_FOLD,
    Column,
    Invariant,
    LeftOutReason,
    Role,
)
from banhammer.pairing.fold_shape import FoldShape
from banhammer.pairing.invariant_artifacts import (
    RULESET_LANGUAGE,
    SOURCE_CHANNEL,
    SOURCE_GROUP,
    SOURCE_LANGUAGE,
    PairingArtifacts,
)
from banhammer.pairing.role_checks import RoleChecks
from banhammer.pairing.settings import InvariantSettings
from banhammer.pairing.violation_lines import describe, found, in_several_folds

CHANNEL_FOLD = "channel_fold"
PARENT_REASON = "parent_reason"
COPY = "_copy"


class SplitInvariantChecker:
    """Runs the split invariants on a set of artifacts."""

    def __init__(self, artifacts: PairingArtifacts, settings: InvariantSettings) -> None:
        """Check `artifacts` against the plan and tolerances in `settings`."""
        self._artifacts = artifacts
        shape = FoldShape(artifacts, settings)
        roles = RoleChecks(artifacts, settings)
        self._checks: dict[Invariant, Callable[[], tuple[str, ...]]] = {
            Invariant.PAIRS_REFERENCE_EXISTING_ROWS: self._pairs_reference_existing_rows,
            Invariant.MESSAGE_PARTITIONS_MATCH_THE_MESSAGES: self._message_copies_match,
            Invariant.RULESET_PARTITIONS_MATCH_THE_RULESETS: self._ruleset_copies_match,
            Invariant.PAIRS_FOLLOW_LANGUAGE: self._pairs_follow_language,
            Invariant.PAIR_ROLES_FOLLOW_THE_FOLDS: roles.roles_follow_the_folds,
            Invariant.NO_TEST_MESSAGE_IN_THE_TRAIN_OF_ITS_FOLD: roles.no_test_message_in_train,
            Invariant.NO_HELD_OUT_RULESET_IN_THE_TRAIN_OF_ITS_FOLD: (
                roles.no_held_out_ruleset_in_train
            ),
            Invariant.NO_MESSAGE_TESTED_IN_TWO_FOLDS: roles.no_message_tested_in_two_folds,
            Invariant.NULL_FOLD_IS_TRAINING_ONLY: roles.null_fold_is_training_only,
            Invariant.NO_DUPLICATE_GROUP_STRADDLES_FOLDS: self._no_duplicate_group_straddles,
            Invariant.NO_CHANNEL_STRADDLES_FOLDS: self._no_channel_straddles,
            Invariant.NO_DUPLICATE_GROUP_TWICE_IN_A_RULESET: self._no_group_twice_in_a_ruleset,
            Invariant.FOLD_COUNT: shape.fold_count,
            Invariant.EVERY_FOLD_HAS_BOTH_LANGUAGES: shape.both_languages,
            Invariant.EVERY_RULESET_HAS_PAIRS_IN_EVERY_FOLD: shape.rulesets_have_test_pairs,
            Invariant.FOLDS_ARE_BALANCED: shape.balanced,
            Invariant.FOLD_LANGUAGE_SHARE_MATCHES: shape.language_share,
            Invariant.EVERY_RULESET_HAS_ITS_QUOTA: shape.quota_met,
            Invariant.PARENT_STAYS_IN_FOLD: self._parent_stays_in_fold,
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

    def _no_duplicate_group_straddles(self) -> tuple[str, ...]:
        return found(
            describe(
                "duplicate group(s) with members in more than one fold",
                in_several_folds(self._artifacts.assigned_source_messages(), Column.DUP_GROUP_ID),
            )
        )

    def _no_channel_straddles(self) -> tuple[str, ...]:
        return found(
            describe(
                "channel(s) with messages in more than one fold",
                in_several_folds(self._artifacts.assigned_source_messages(), Column.CHANNEL_ID),
            )
        )

    def _no_group_twice_in_a_ruleset(self) -> tuple[str, ...]:
        tested = self._artifacts.pairs_with_sources().filter(pl.col(Column.ROLE) == Role.TEST.value)
        twice = tested.group_by(Column.RULESET_ID, SOURCE_GROUP).len().filter(pl.col("len") > 1)
        return found(
            describe(
                "(ruleset, duplicate group) combination(s) paired more than once",
                twice[Column.RULESET_ID] + "/" + twice[SOURCE_GROUP],
            )
        )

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
                artifacts.test_pairs().filter(excluded)[Column.PAIR_ID],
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

    def _parent_stays_in_fold(self) -> tuple[str, ...]:
        artifacts = self._artifacts
        linked = (
            artifacts.pairs_with_sources()
            .filter(pl.col(Column.ROLE) == Role.TEST.value)
            .join(artifacts.message_folds(), on=Column.MESSAGE_ID)
            .filter(pl.col(Column.PARENT_MESSAGE_ID).is_not_null())
        )
        channel_folds = (
            artifacts.assigned_source_messages()
            .select(Column.CHANNEL_ID, pl.col(Column.FOLD).alias(CHANNEL_FOLD))
            .unique()
        )
        parents = artifacts.message_partitions.select(
            pl.col(Column.MESSAGE_ID).alias(Column.PARENT_MESSAGE_ID),
            pl.col(Column.FOLD).alias(PARENT_FOLD),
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
                "pair(s) whose parent channel is in another fold",
                linked.join(
                    channel_folds, left_on=Column.PARENT_CHANNEL_ID, right_on=Column.CHANNEL_ID
                ).filter(pl.col(CHANNEL_FOLD) != pl.col(MESSAGE_FOLD))[Column.PAIR_ID],
            ),
            describe(
                "pair(s) whose parent message is in another fold",
                pool_parents.filter(
                    pl.col(PARENT_FOLD).is_not_null()
                    & (pl.col(PARENT_FOLD) != pl.col(MESSAGE_FOLD))
                )[Column.PAIR_ID],
            ),
            describe(
                "pair(s) whose parent message was cut out of its duplicate group",
                pool_parents.filter(pl.col(PARENT_REASON) == LeftOutReason.GROUP_CUT.value)[
                    Column.PAIR_ID
                ],
            ),
        )
