"""Pooling the test sets of the outer folds into one evaluation frame (D42).

Functional module: a stateless transformation of the frames of the folds.
"""

from collections.abc import Mapping

import polars as pl

from banhammer.evaluation.constants import Column, FoldColumn
from banhammer.evaluation.errors import EmptyEvaluationError, FoldPoolingError


def pool_folds(frames: Mapping[int, pl.DataFrame]) -> pl.DataFrame:
    """One model's test-set predictions of every outer fold as one frame, with a `fold` column.

    Each pair is in the test set of one fold, so the pooled frame has each pair once, ordered by
    pair id whatever the order of `frames`; models pooled over the same folds are therefore
    aligned for a paired comparison. Rows keep the `split` their fold gave them, so each ruleset
    is `held_out` in the rows of its own fold and `seen` in the others, and the bootstrap of the
    pooled frame resamples all the rulesets together.

    Args:
        frames: The predictions on the test set of each fold, by fold number.

    Raises:
        EmptyEvaluationError: `frames` is empty.
        FoldPoolingError: A frame has a `fold` column already, the frames differ in their
            columns, or a pair is in the test set of more than one fold.
    """
    if not frames:
        message = "no fold to pool"
        raise EmptyEvaluationError(message)
    columns = _shared_columns(frames)
    pooled = pl.concat(
        [
            frame.select(columns).with_columns(pl.lit(fold).alias(FoldColumn.FOLD))
            for fold, frame in frames.items()
        ]
    ).sort(Column.PAIR_ID)
    repeated = pooled.filter(pl.col(Column.PAIR_ID).is_duplicated())
    if not repeated.is_empty():
        message = (
            f"{repeated[Column.PAIR_ID].n_unique()} pair(s) are in the test set of more than one "
            f"fold, among folds {sorted(repeated[FoldColumn.FOLD].unique().to_list())}"
        )
        raise FoldPoolingError(message)
    return pooled.select(*columns, FoldColumn.FOLD)


def _shared_columns(frames: Mapping[int, pl.DataFrame]) -> list[str]:
    first = next(iter(frames.values())).columns
    if FoldColumn.FOLD in first or any(
        FoldColumn.FOLD in frame.columns for frame in frames.values()
    ):
        message = f"the frames of the folds must not have a {FoldColumn.FOLD.value} column already"
        raise FoldPoolingError(message)
    if any(set(frame.columns) != set(first) for frame in frames.values()):
        message = "the frames of the folds have different columns"
        raise FoldPoolingError(message)
    return first
