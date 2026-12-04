"""Joining the sampling table to a predictions frame: the source and the importance weight (D44).

Functional module: a stateless transformation of two frames.

Mining and external sets make the pairs a non-uniform sample of the messages. The table has one
row per pair: where the message came from and the probability that it entered the sample. The
importance weight of a pair is the inverse of that probability, so a metric computed with the
weights estimates the same quantity on the whole pool that a uniform sample would. Errors name
columns and counts, never values (H12).
"""

import polars as pl

from banhammer.evaluation.constants import Column, OptionalColumn, SamplingColumn
from banhammer.evaluation.errors import InvalidFrameError


def attach_sampling(frame: pl.DataFrame, sampling: pl.DataFrame) -> pl.DataFrame:
    """`frame` with the `source` and `weight` columns of its pairs, in the order of its rows.

    Pairs of `sampling` that `frame` does not hold are ignored: the table covers the whole pool.

    Raises:
        InvalidFrameError: `frame` has a `source` or `weight` column already, `sampling` lacks a
            column, repeats a pair, has an empty source or an inclusion probability that is not
            in `(0, 1]`, or a pair of `frame` has no row in it.
    """
    _check_sampling(sampling)
    taken = sorted({OptionalColumn.SOURCE, OptionalColumn.WEIGHT} & set(frame.columns))
    if taken:
        message = f"the frame has the sampling column(s) already: {', '.join(taken)}"
        raise InvalidFrameError(message)
    rows = sampling.select(
        pl.col(SamplingColumn.PAIR_ID).alias(Column.PAIR_ID),
        pl.col(SamplingColumn.SOURCE).alias(OptionalColumn.SOURCE),
        (1.0 / pl.col(SamplingColumn.INCLUSION_PROBABILITY)).alias(OptionalColumn.WEIGHT),
    )
    joined = frame.join(rows, on=Column.PAIR_ID, how="left", maintain_order="left")
    missing = joined.get_column(OptionalColumn.SOURCE).null_count()
    if missing:
        message = f"{missing} pair(s) of the frame have no row in the sampling table"
        raise InvalidFrameError(message)
    return joined


def _check_sampling(sampling: pl.DataFrame) -> None:
    absent = sorted(set(SamplingColumn) - set(sampling.columns))
    if absent:
        message = f"the sampling table lacks columns: {', '.join(absent)}"
        raise InvalidFrameError(message)
    if sampling.get_column(SamplingColumn.PAIR_ID).n_unique() != sampling.height:
        message = f"column '{SamplingColumn.PAIR_ID}' of the sampling table holds a repeated id"
        raise InvalidFrameError(message)
    source = pl.col(SamplingColumn.SOURCE)
    unknown_source = sampling.select((source.is_null() | (source == "")).sum()).item()
    if unknown_source:
        message = (
            f"column '{SamplingColumn.SOURCE}' of the sampling table holds {unknown_source} "
            "null or empty values"
        )
        raise InvalidFrameError(message)
    probability = pl.col(SamplingColumn.INCLUSION_PROBABILITY).cast(pl.Float64, strict=False)
    in_range = (probability > 0.0) & (probability <= 1.0)
    invalid = sampling.select((~in_range.fill_null(value=False)).sum()).item()
    if invalid:
        message = (
            f"column '{SamplingColumn.INCLUSION_PROBABILITY}' of the sampling table holds "
            f"{invalid} values that are null or outside (0, 1]"
        )
        raise InvalidFrameError(message)
