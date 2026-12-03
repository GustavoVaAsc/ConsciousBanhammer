"""Lines that describe a violated invariant: counts and a few ids, never text (H12).

Functional module: stateless formatting of the offenders a check found.
"""

import polars as pl

from banhammer.pairing.constants import EXAMPLE_LIMIT, Column

DISTINCT_FOLDS = "folds"


def describe(what: str, offenders: pl.Series) -> str | None:
    """`<count> <what>, e.g. <ids>`, or `None` when there is no offender."""
    if offenders.is_empty():
        return None
    examples = ", ".join(str(value) for value in offenders.unique().sort().head(EXAMPLE_LIMIT))
    return f"{offenders.len()} {what}, e.g. {examples}"


def describe_by_fold(what: str, offenders: pl.DataFrame, key: str) -> tuple[str, ...]:
    """`fold <k>: <count> <what>, e.g. <ids>` for each fold that has offenders, in fold order.

    `offenders` has a `fold` column and the `key` column that names each offender.
    """
    lines = (
        (fold, describe(what, group[key]))
        for (fold,), group in sorted(offenders.partition_by(Column.FOLD, as_dict=True).items())
    )
    return tuple(f"fold {fold}: {line}" for fold, line in lines if line is not None)


def found(*lines: str | None) -> tuple[str, ...]:
    """The lines that describe a violation, without the `None` of the checks that found none."""
    return tuple(line for line in lines if line is not None)


def in_several_folds(frame: pl.DataFrame, key: str) -> pl.Series:
    """The values of `key` that occur in more than one fold of `frame`."""
    spread = frame.group_by(key).agg(pl.col(Column.FOLD).n_unique().alias(DISTINCT_FOLDS))
    return spread.filter(pl.col(DISTINCT_FOLDS) > 1)[key]
