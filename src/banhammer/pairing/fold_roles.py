"""The role of every sampled pair in every outer fold (D42).

Functional module: one stateless expansion of the sampled pairs into the rows of the folds.

A pair of ruleset R and a message of channel C is in the test set of the fold of C, whatever the
fold of R: the fold's test set pairs every ruleset, held out or seen, with the messages of its own
channels, and the ruleset is `ruleset_heldout` there when it is held out in that fold. The pair is
in the training set of every other fold except the fold that holds R out, so no fold trains on
a test message or on a held-out ruleset.
"""

import polars as pl

from banhammer.pairing.constants import MESSAGE_FOLD, RULESET_FOLD, Column, Role

ID_COLUMNS = (Column.PAIR_ID, Column.RULESET_ID, Column.MESSAGE_ID, Column.LANGUAGE)


def expand_roles(sampled: pl.DataFrame, rulesets: pl.DataFrame, n_folds: int) -> pl.DataFrame:
    """The rows of every fold: `sampled` pairs with `fold`, `role` and `ruleset_heldout`.

    `sampled` has `fold`, the fold of the message's channel, and `rulesets` the fold in which each
    ruleset is held out. The rows are ordered by fold, role, ruleset and message.
    """
    pairs = sampled.rename({Column.FOLD: MESSAGE_FOLD}).join(
        rulesets.select(Column.RULESET_ID, pl.col(Column.FOLD).alias(RULESET_FOLD)),
        on=Column.RULESET_ID,
    )
    tested = pairs.select(
        *ID_COLUMNS,
        pl.col(MESSAGE_FOLD).alias(Column.FOLD),
        pl.lit(Role.TEST.value).alias(Column.ROLE),
        (pl.col(RULESET_FOLD) == pl.col(MESSAGE_FOLD)).alias(Column.RULESET_HELDOUT),
    )
    folds = pl.DataFrame({Column.FOLD: range(1, n_folds + 1)}, schema={Column.FOLD: pl.Int64})
    trained = (
        pairs.join(folds, how="cross")
        .filter(
            (pl.col(Column.FOLD) != pl.col(MESSAGE_FOLD))
            & (pl.col(Column.FOLD) != pl.col(RULESET_FOLD))
        )
        .select(
            *ID_COLUMNS,
            Column.FOLD,
            pl.lit(Role.TRAIN.value).alias(Column.ROLE),
            pl.lit(value=False).alias(Column.RULESET_HELDOUT),
        )
    )
    return pl.concat([tested, trained]).sort(
        Column.FOLD, Column.ROLE, Column.RULESET_ID, Column.MESSAGE_ID
    )


def expand_training_only_roles(
    sampled: pl.DataFrame, rulesets: pl.DataFrame, n_folds: int
) -> pl.DataFrame:
    """The rows of the pairs of training-only messages (D44): training rows, never a test row.

    `sampled` has no `fold`. A pair is in the training set of every fold but the one that holds
    its ruleset out, so a held-out ruleset is never trained on and the message is never tested.
    """
    pairs = sampled.join(
        rulesets.select(Column.RULESET_ID, pl.col(Column.FOLD).alias(RULESET_FOLD)),
        on=Column.RULESET_ID,
    )
    folds = pl.DataFrame({Column.FOLD: range(1, n_folds + 1)}, schema={Column.FOLD: pl.Int64})
    return (
        pairs.join(folds, how="cross")
        .filter(pl.col(Column.FOLD) != pl.col(RULESET_FOLD))
        .select(
            *ID_COLUMNS,
            Column.FOLD,
            pl.lit(Role.TRAIN.value).alias(Column.ROLE),
            pl.lit(value=False).alias(Column.RULESET_HELDOUT),
        )
        .sort(Column.FOLD, Column.ROLE, Column.RULESET_ID, Column.MESSAGE_ID)
    )
