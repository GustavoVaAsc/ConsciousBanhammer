from collections.abc import Mapping, Sequence

import polars as pl

from banhammer.evaluation import (
    Column,
    EvaluationData,
    EvaluationSettings,
    Split,
    parse_frame,
)

SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    Column.PAIR_ID: pl.String,
    Column.RULESET_ID: pl.String,
    Column.CHANNEL_ID: pl.String,
    Column.GOLD_VERDICT: pl.String,
    Column.PRED_VERDICT: pl.String,
    Column.GOLD_SEVERITY: pl.Int64,
    Column.PRED_SEVERITY: pl.Int64,
    Column.GOLD_RULE: pl.String,
    Column.PRED_RULE: pl.String,
    Column.PROBABILITY_V0: pl.Float64,
    Column.PROBABILITY_V1: pl.Float64,
    Column.PROBABILITY_V2: pl.Float64,
    Column.PROBABILITY_V3: pl.Float64,
    Column.CONTRAST_PAIR_ID: pl.String,
    Column.LANGUAGE: pl.String,
    Column.PLATFORM: pl.String,
    Column.RULE_TYPE: pl.String,
    Column.SPLIT: pl.String,
    Column.CLUSTER_NOVELTY: pl.String,
    Column.CONTEXT_SOURCE: pl.String,
    Column.IDENTITY_GROUP: pl.String,
    Column.DIALECT: pl.String,
}
DEFAULT_ROW: dict[str, object] = {
    Column.RULESET_ID: "r1",
    Column.CHANNEL_ID: "ch0",
    Column.GOLD_VERDICT: "V0",
    Column.PRED_VERDICT: "V0",
    Column.LANGUAGE: "en",
    Column.PLATFORM: "discord",
    Column.SPLIT: Split.SEEN,
}
SETTINGS = EvaluationSettings(
    n_resamples=200,
    confidence_level=0.9,
    min_slice_size=3,
    calibration_bins=10,
    min_rulesets=2,
    channel_level=True,
)


def prediction_frame(rows: Sequence[Mapping[str, object]]) -> pl.DataFrame:
    full = [
        dict.fromkeys(SCHEMA) | DEFAULT_ROW | {Column.PAIR_ID: f"p{index}"} | dict(row)
        for index, row in enumerate(rows)
    ]
    return pl.DataFrame(full, schema=SCHEMA)


def parsed(rows: Sequence[Mapping[str, object]]) -> EvaluationData:
    return parse_frame(prediction_frame(rows))


def verdict_rows(
    gold: Sequence[str], pred: Sequence[str], ruleset: str = "r1"
) -> list[dict[str, object]]:
    return [
        {Column.GOLD_VERDICT: g, Column.PRED_VERDICT: p, Column.RULESET_ID: ruleset}
        for g, p in zip(gold, pred, strict=True)
    ]


def with_sampling(
    frame: pl.DataFrame,
    *,
    weights: Sequence[object] | None = None,
    sources: Sequence[str | None] | None = None,
) -> pl.DataFrame:
    extra = {
        name: pl.Series(name, values)
        for name, values in (("weight", weights), ("source", sources))
        if values is not None
    }
    return frame.with_columns(**extra)
