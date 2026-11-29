"""Lines that describe a violated invariant: counts and a few ids, never text (H12).

Functional module: stateless formatting of the offenders a check found.
"""

import polars as pl

from banhammer.pairing.constants import EXAMPLE_LIMIT, Column

DISTINCT_PARTITIONS = "partitions"


def describe(what: str, offenders: pl.Series) -> str | None:
    """`<count> <what>, e.g. <ids>`, or `None` when there is no offender."""
    if offenders.is_empty():
        return None
    examples = ", ".join(str(value) for value in offenders.unique().sort().head(EXAMPLE_LIMIT))
    return f"{offenders.len()} {what}, e.g. {examples}"


def found(*lines: str | None) -> tuple[str, ...]:
    """The lines that describe a violation, without the `None` of the checks that found none."""
    return tuple(line for line in lines if line is not None)


def in_several_partitions(frame: pl.DataFrame, key: str) -> pl.Series:
    """The values of `key` that occur in more than one partition of `frame`."""
    spread = frame.group_by(key).agg(pl.col(Column.PARTITION).n_unique().alias(DISTINCT_PARTITIONS))
    return spread.filter(pl.col(DISTINCT_PARTITIONS) > 1)[key]
