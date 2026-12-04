"""The invariants on the roles of the pairs in each outer fold (D42).

Fold k's test set pairs every ruleset with the messages of fold-k channels; its training set pairs
the rulesets not held out in k with the messages of the other channels. A message of the test set
must therefore never be in the training set of its fold, and neither may a ruleset held out in it.
"""

import polars as pl

from banhammer.pairing.constants import MESSAGE_FOLD, RULESET_FOLD, Column, LeftOutReason, Role
from banhammer.pairing.invariant_artifacts import PairingArtifacts
from banhammer.pairing.settings import InvariantSettings
from banhammer.pairing.violation_lines import describe, describe_by_fold, found, in_several_folds

ROWS = "rows"


class RoleChecks:
    """Checks that the rows of each pair are in the folds and roles that D42 gives them."""

    def __init__(self, artifacts: PairingArtifacts, settings: InvariantSettings) -> None:
        """Check `artifacts` against the `settings.outer_folds` planned folds."""
        self._artifacts = artifacts
        self._n_folds = settings.outer_folds

    def roles_follow_the_folds(self) -> tuple[str, ...]:
        """Each pair is tested in the fold of its message and trained in the others but its own.

        A message in no fold (training-only, D44) is never tested and is trained in every fold
        but the one that holds its ruleset out.
        """
        joined = self._artifacts.pairs_with_folds()
        tested = pl.col(Column.ROLE) == Role.TEST.value
        heldout = tested & (pl.col(RULESET_FOLD) == pl.col(Column.FOLD))
        return found(
            describe(
                "test pair(s) outside the fold of their message",
                joined.filter(tested & pl.col(Column.FOLD).ne_missing(pl.col(MESSAGE_FOLD)))[
                    Column.PAIR_ID
                ],
            ),
            describe(
                "pair(s) whose held-out flag differs from the fold of their ruleset",
                joined.filter(pl.col(Column.RULESET_HELDOUT) != heldout)[Column.PAIR_ID],
            ),
            describe(
                "pair(s) missing a row of a fold or holding one too many",
                self._pairs_with_unexpected_rows(joined),
            ),
        )

    def no_test_message_in_train(self) -> tuple[str, ...]:
        """No message of a fold's test set is in that fold's training set."""
        tested = self._artifacts.test_pairs().select(Column.FOLD, Column.MESSAGE_ID).unique()
        trained = self._artifacts.train_pairs().select(Column.FOLD, Column.MESSAGE_ID).unique()
        leaked = tested.join(trained, on=[Column.FOLD, Column.MESSAGE_ID])
        return found(
            *describe_by_fold(
                "message(s) in both the test and the training set", leaked, Column.MESSAGE_ID
            )
        )

    def no_held_out_ruleset_in_train(self) -> tuple[str, ...]:
        """No ruleset held out in a fold is in that fold's training set."""
        trained = self._artifacts.train_pairs().join(
            self._artifacts.ruleset_folds(), on=Column.RULESET_ID
        )
        leaked = trained.filter(pl.col(Column.FOLD) == pl.col(RULESET_FOLD))
        return found(
            *describe_by_fold("held-out ruleset(s) in the training set", leaked, Column.RULESET_ID)
        )

    def no_message_tested_in_two_folds(self) -> tuple[str, ...]:
        """A message is in the test set of one fold only."""
        return found(
            describe(
                "message(s) in the test set of more than one fold",
                in_several_folds(self._artifacts.test_pairs(), Column.MESSAGE_ID),
            )
        )

    def null_fold_is_training_only(self) -> tuple[str, ...]:
        """A paired message in no fold is training-only, and a training-only message has no fold.

        Any other message left out of the folds (a command, a cut duplicate) must never be paired.
        """
        partitions = self._artifacts.message_partitions
        training_only = pl.col(Column.LEFT_OUT_REASON).eq_missing(LeftOutReason.TRAINING_ONLY.value)
        no_fold = pl.col(Column.FOLD).is_null()
        paired = self._artifacts.pairs.select(Column.MESSAGE_ID).unique()
        return found(
            describe(
                "paired message(s) in no fold that are not training-only",
                partitions.join(paired, on=Column.MESSAGE_ID).filter(no_fold & ~training_only)[
                    Column.MESSAGE_ID
                ],
            ),
            describe(
                "training-only message(s) that have a fold",
                partitions.filter(~no_fold & training_only)[Column.MESSAGE_ID],
            ),
        )

    def _pairs_with_unexpected_rows(self, joined: pl.DataFrame) -> pl.Series:
        """The ids of the pairs whose number of rows is not one test row and the training rows.

        A pair is trained in every fold but that of its message and that of its ruleset, which
        are one fold when they coincide. A pair of a message in no fold has no test row and is
        trained in every fold but that of its ruleset.
        """
        rows = joined.group_by(Column.PAIR_ID, MESSAGE_FOLD, RULESET_FOLD).agg(pl.len().alias(ROWS))
        different = pl.col(MESSAGE_FOLD) != pl.col(RULESET_FOLD)
        expected = (
            pl.when(pl.col(MESSAGE_FOLD).is_null())
            .then(self._n_folds - 1)
            .otherwise(self._n_folds - different.cast(pl.Int64))
        )
        return rows.filter(pl.col(ROWS) != expected)[Column.PAIR_ID]
