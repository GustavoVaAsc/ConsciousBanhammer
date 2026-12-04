"""Validation of a predictions frame and its conversion into `EvaluationData`.

Functional module: a stateless conversion of a Polars frame into arrays, built from expressions;
it has no state to keep and no collaborator to inject.

The frame has one row per evaluation pair and every column of `Column`; the nullable columns are
the severities, the rules, the probabilities, the contrast pair id, and the slice columns other
than language, platform and split. The columns of `OptionalColumn` are read when present: `weight`
(positive and finite, no nulls) and `source` (no nulls). Errors name columns and counts, never
values (H12).
"""

from collections.abc import Collection, Mapping

import numpy as np
import polars as pl

from banhammer.core.constants import SEVERITY_MAX, SEVERITY_MIN
from banhammer.evaluation.constants import (
    CONTRAST_PAIR_SIZE,
    CONTRAST_UNIT_PREFIX,
    DIALECT_CODES,
    IDENTITY_CODES,
    MISSING_CODE,
    NON_NULL_COLUMNS,
    PAIR_UNIT_PREFIX,
    PROBABILITY_COLUMNS,
    PROBABILITY_SUM_TOLERANCE,
    SLICE_COLUMNS,
    TIE_TOLERANCE,
    VERDICT_CODES,
    ClusterNovelty,
    Column,
    DerivedColumn,
    OptionalColumn,
    SliceColumn,
    Split,
)
from banhammer.evaluation.errors import EmptyEvaluationError, InvalidFrameError
from banhammer.evaluation.evaluation_data import EvaluationData, MetricInputs, ObjectArray
from banhammer.evaluation.metrics import BoolArray, FloatArray, IntArray


def parse_frame(frame: pl.DataFrame) -> EvaluationData:
    """The arrays of `frame`, the predictions of one model on the evaluation pairs.

    Raises:
        InvalidFrameError: A column is missing, a required one holds a null, a value is outside
            its closed set or range, a pair id repeats, probabilities are not a distribution
            or do not put the predicted verdict first, or a contrast pair is not two pairs.
        EmptyEvaluationError: The frame has no rows.
    """
    _check_shape(frame)
    true_verdict = _codes(frame, Column.GOLD_VERDICT, VERDICT_CODES)
    pred_verdict = _codes(frame, Column.PRED_VERDICT, VERDICT_CODES)
    true_severity = _severity_column(frame, Column.GOLD_SEVERITY)
    pred_severity = _severity_column(frame, Column.PRED_SEVERITY)
    citation_scored, citation_correct = _citations(frame)
    probabilities, probability_scored = _probabilities(frame, pred_verdict)
    contrast_member, contrast_solved = _contrast_pairs(frame)
    inputs = MetricInputs(
        true_verdict=true_verdict,
        pred_verdict=pred_verdict,
        true_severity=true_severity,
        pred_severity=pred_severity,
        severity_scored=(true_severity != MISSING_CODE) & (pred_severity != MISSING_CODE),
        citation_scored=citation_scored,
        citation_correct=citation_correct,
        probabilities=probabilities,
        probability_scored=probability_scored,
        contrast_member=contrast_member,
        contrast_solved=contrast_solved,
        identity_group=_codes(frame, Column.IDENTITY_GROUP, IDENTITY_CODES),
        dialect_group=_codes(frame, Column.DIALECT, DIALECT_CODES),
        weights=_weights(frame),
    )
    return EvaluationData(
        pair_ids=frame.get_column(Column.PAIR_ID).to_numpy(),
        ruleset_codes=_factorize(frame.get_column(Column.RULESET_ID)),
        channel_codes=_factorize(frame.get_column(Column.CHANNEL_ID)),
        unit_codes=_factorize(frame.select(_unit_key()).to_series()),
        gold_rules=np.array(frame.get_column(Column.GOLD_RULE).to_list(), dtype=object),
        attributes=_attributes(frame),
        inputs=inputs,
    )


def _check_shape(frame: pl.DataFrame) -> None:
    missing = sorted(set(Column) - set(frame.columns))
    if missing:
        message = f"the frame lacks columns: {', '.join(missing)}"
        raise InvalidFrameError(message)
    if not frame.height:
        message = "the frame has no rows"
        raise EmptyEvaluationError(message)
    for column in NON_NULL_COLUMNS:
        _reject_nulls(frame, column)
    if frame.get_column(Column.PAIR_ID).n_unique() != frame.height:
        message = f"column '{Column.PAIR_ID}' holds a repeated id"
        raise InvalidFrameError(message)
    _check_closed_set(frame, Column.SPLIT, {member.value for member in Split})
    _check_closed_set(frame, Column.CLUSTER_NOVELTY, {member.value for member in ClusterNovelty})


def _reject_nulls(frame: pl.DataFrame, column: Column | OptionalColumn) -> None:
    count = frame.get_column(column).null_count()
    if count:
        message = f"column '{column}' holds {count} nulls"
        raise InvalidFrameError(message)


def _check_closed_set(frame: pl.DataFrame, column: Column, allowed: Collection[str]) -> None:
    values = frame.get_column(column).drop_nulls()
    unknown = int((~values.is_in(list(allowed))).sum())
    if unknown:
        message = f"column '{column}' holds {unknown} values outside {sorted(allowed)}"
        raise InvalidFrameError(message)


def _codes(frame: pl.DataFrame, column: Column, codes: Mapping[str, int]) -> IntArray:
    _check_closed_set(frame, column, codes)
    mapped = frame.get_column(column).replace_strict(codes, default=None, return_dtype=pl.Int64)
    return mapped.fill_null(MISSING_CODE).to_numpy().astype(np.intp)


def _severity_column(frame: pl.DataFrame, column: Column) -> IntArray:
    try:
        values = frame.get_column(column).cast(pl.Int64, strict=True)
    except pl.exceptions.PolarsError as error:
        message = f"column '{column}' is not an integer column"
        raise InvalidFrameError(message) from error
    defined = values.drop_nulls()
    outside = int(((defined < SEVERITY_MIN) | (defined > SEVERITY_MAX)).sum())
    if outside:
        message = f"column '{column}' holds {outside} severities outside 0..{SEVERITY_MAX}"
        raise InvalidFrameError(message)
    return values.fill_null(MISSING_CODE).to_numpy().astype(np.intp)


def _citations(frame: pl.DataFrame) -> tuple[BoolArray, BoolArray]:
    gold = frame.get_column(Column.GOLD_RULE)
    scored = gold.is_not_null().to_numpy()
    matches = (gold == frame.get_column(Column.PRED_RULE)).fill_null(value=False).to_numpy()
    return scored, scored & matches


def _probabilities(frame: pl.DataFrame, pred_verdict: IntArray) -> tuple[FloatArray, BoolArray]:
    columns = [column.value for column in PROBABILITY_COLUMNS]
    nulls = frame.select(pl.col(columns).is_null()).to_numpy()
    absent = nulls.all(axis=1)
    if (nulls.any(axis=1) & ~absent).any():
        message = f"columns {columns} are set in part of a row and null in the rest"
        raise InvalidFrameError(message)
    try:
        matrix = frame.select(pl.col(columns).cast(pl.Float64, strict=True)).to_numpy()
    except pl.exceptions.PolarsError as error:
        message = f"columns {columns} are not numeric"
        raise InvalidFrameError(message) from error
    scored = ~absent
    matrix = np.where(scored[:, None], matrix, 0.0)
    _check_distributions(matrix, scored, columns)
    _check_prediction_is_most_probable(matrix, scored, pred_verdict)
    return matrix, scored


def _check_distributions(matrix: FloatArray, scored: BoolArray, columns: list[str]) -> None:
    not_a_number = np.isnan(matrix).any(axis=1)
    if (scored & not_a_number).any():
        message = f"columns {columns} hold NaN in {int((scored & not_a_number).sum())} rows"
        raise InvalidFrameError(message)
    out_of_range = ((matrix < 0.0) | (matrix > 1.0)).any(axis=1)
    off_sum = np.abs(matrix.sum(axis=1) - 1.0) > PROBABILITY_SUM_TOLERANCE
    invalid = scored & (out_of_range | off_sum)
    if invalid.any():
        message = (
            f"columns {columns} are not probabilities that sum to 1 in {int(invalid.sum())} rows"
        )
        raise InvalidFrameError(message)


def _check_prediction_is_most_probable(
    matrix: FloatArray, scored: BoolArray, pred_verdict: IntArray
) -> None:
    given = matrix[np.arange(matrix.shape[0]), pred_verdict]
    wrong = scored & (given < matrix.max(axis=1) - TIE_TOLERANCE)
    if wrong.any():
        message = (
            f"column '{Column.PRED_VERDICT}' is not the most probable verdict of the "
            f"probabilities in {int(wrong.sum())} rows"
        )
        raise InvalidFrameError(message)


def _contrast_pairs(frame: pl.DataFrame) -> tuple[BoolArray, BoolArray]:
    contrast = pl.col(Column.CONTRAST_PAIR_ID)
    correct = pl.col(Column.GOLD_VERDICT) == pl.col(Column.PRED_VERDICT)
    groups = frame.select(
        contrast.is_not_null().alias("member"),
        pl.len().over(contrast).alias("size"),
        correct.all().over(contrast).alias("solved"),
    )
    members = groups.get_column("member").to_numpy()
    malformed = members & (groups.get_column("size").to_numpy() != CONTRAST_PAIR_SIZE)
    if malformed.any():
        message = (
            f"column '{Column.CONTRAST_PAIR_ID}': {int(malformed.sum())} rows are in a "
            f"contrast pair that does not hold {CONTRAST_PAIR_SIZE} pairs"
        )
        raise InvalidFrameError(message)
    return members, members & groups.get_column("solved").to_numpy()


def _unit_key() -> pl.Expr:
    contrast = pl.col(Column.CONTRAST_PAIR_ID)
    return pl.coalesce(
        pl.lit(CONTRAST_UNIT_PREFIX) + contrast,
        pl.lit(PAIR_UNIT_PREFIX) + pl.col(Column.PAIR_ID),
    )


def _factorize(values: pl.Series) -> IntArray:
    return np.unique(values.to_numpy(), return_inverse=True)[1].reshape(-1).astype(np.intp)


def _weights(frame: pl.DataFrame) -> FloatArray:
    if OptionalColumn.WEIGHT not in frame.columns:
        return np.ones(frame.height)
    try:
        values = frame.get_column(OptionalColumn.WEIGHT).cast(pl.Float64, strict=True)
    except pl.exceptions.PolarsError as error:
        message = f"column '{OptionalColumn.WEIGHT}' is not numeric"
        raise InvalidFrameError(message) from error
    invalid = ~(values.is_finite() & (values > 0.0)).fill_null(value=False)
    if invalid.any():
        message = (
            f"column '{OptionalColumn.WEIGHT}' holds {int(invalid.sum())} values that are null, "
            "not finite or not positive"
        )
        raise InvalidFrameError(message)
    _check_contrast_weights(frame, values)
    return values.to_numpy().astype(np.float64)


def _check_contrast_weights(frame: pl.DataFrame, weights: pl.Series) -> None:
    disagreeing = (
        frame.select(pl.col(Column.CONTRAST_PAIR_ID), weights.alias(OptionalColumn.WEIGHT))
        .drop_nulls(Column.CONTRAST_PAIR_ID)
        .group_by(Column.CONTRAST_PAIR_ID)
        .agg(pl.col(OptionalColumn.WEIGHT).n_unique())
        .filter(pl.col(OptionalColumn.WEIGHT) > 1)
        .height
    )
    if disagreeing:
        message = (
            f"column '{OptionalColumn.WEIGHT}': {disagreeing} contrast pair(s) have members "
            "with different weights, but both are one message and enter the sample together"
        )
        raise InvalidFrameError(message)


def _attributes(frame: pl.DataFrame) -> Mapping[SliceColumn, ObjectArray]:
    if OptionalColumn.SOURCE in frame.columns:
        _reject_nulls(frame, OptionalColumn.SOURCE)
    held_out = pl.col(Column.SPLIT) == Split.HELD_OUT
    columns = frame.with_columns(
        pl.when(held_out)
        .then(pl.col(Column.RULESET_ID))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias(DerivedColumn.HELDOUT_RULESET)
    )
    return {
        column: np.array(columns.get_column(column).to_list(), dtype=object)
        for column in SLICE_COLUMNS
        if column in columns.columns
    }
