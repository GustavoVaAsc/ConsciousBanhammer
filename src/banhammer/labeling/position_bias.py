"""The position-bias metric of the Stage-1 labels: where the cited primary rule sits in its ruleset.

Functional module: statistics over a labels frame, stateless.

The system turn of the verdict prompt lists the rules in the ruleset's fixed order, and the
shuffle of the ids in the user turn does not remove that order. A judge that favours the first or
the last rule would show it here: the normalized position of the primary rule (the first cited id)
is 0 for the first rule of its ruleset and 1 for the last. The metric reports the observed share
of cited pairs in equal-width bins of that position, overall, by Stage-1 verdict and by ruleset,
next to the share a uniform choice among the rules of each pair's ruleset would give. Its mean is
0.5 under that expectation. A ruleset with a single rule has no position and is left out. Counts
and shares only, never a message, a pair id or a rule text (H12). The calibration gate compares
the metric with the human labels; this run only reports it.
"""

from collections.abc import Mapping, Sequence

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict

from banhammer.labeling.constants import (
    POSITION_BIN_COUNT,
    RULE_IDS_COLUMN,
    RULESET_ID_COLUMN,
    VERDICT_COLUMN,
)
from banhammer.labeling.errors import Stage1InputError

PRIMARY_RULE_COLUMN = "primary_rule_id"
POSITION_COLUMN = "position"
RULE_COUNT_COLUMN = "rule_count"
NORMALIZED_COLUMN = "normalized_position"
BIN_COLUMN = "position_bin"
LOOKUP_COLUMNS = (RULESET_ID_COLUMN, PRIMARY_RULE_COLUMN, POSITION_COLUMN, RULE_COUNT_COLUMN)


class PositionHistogram(BaseModel):
    """The primary rules of a group of pairs by normalized position, against the uniform case.

    `observed` and `expected` are shares of `cited`, one per equal-width bin of the position
    between 0 (the first rule) and 1 (the last); `expected` is what choosing uniformly among the
    rules of each pair's own ruleset would give. `mean` is the observed mean position, 0.5 under
    the uniform choice.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cited: int
    mean: float | None
    observed: tuple[float, ...]
    expected: tuple[float, ...]


class PositionBias(BaseModel):
    """The position histogram overall, by Stage-1 verdict and by ruleset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    overall: PositionHistogram
    by_verdict: dict[str, PositionHistogram]
    by_ruleset: dict[str, PositionHistogram]


def measure_position_bias(
    labels: pl.DataFrame, rule_orders: Mapping[str, Sequence[str]]
) -> PositionBias:
    """The position bias of `labels`, which has `ruleset_id`, `verdict` and `rule_ids`.

    `rule_orders` maps each ruleset id to its rule ids in the order the prompt lists them.

    Raises:
        Stage1InputError: A cited primary rule is not a rule of its ruleset's order.
    """
    cited = _positioned(labels, rule_orders)
    expected = {
        ruleset_id: _uniform_shares(len(order))
        for ruleset_id, order in rule_orders.items()
        if len(order) > 1
    }
    return PositionBias(
        overall=_histogram(cited, expected),
        by_verdict=_histograms_by(cited, VERDICT_COLUMN, expected),
        by_ruleset=_histograms_by(cited, RULESET_ID_COLUMN, expected),
    )


def _positioned(labels: pl.DataFrame, rule_orders: Mapping[str, Sequence[str]]) -> pl.DataFrame:
    answered = labels.filter(pl.col(RULE_IDS_COLUMN).list.len() > 0).select(
        RULESET_ID_COLUMN,
        VERDICT_COLUMN,
        pl.col(RULE_IDS_COLUMN).list.first().alias(PRIMARY_RULE_COLUMN),
    )
    lookup = pl.DataFrame(
        [
            (ruleset_id, rule_id, position, len(order))
            for ruleset_id, order in rule_orders.items()
            for position, rule_id in enumerate(order)
        ],
        schema=dict(zip(LOOKUP_COLUMNS, (pl.String, pl.String, pl.Int64, pl.Int64), strict=True)),
        orient="row",
    )
    joined = answered.join(lookup, on=[RULESET_ID_COLUMN, PRIMARY_RULE_COLUMN], how="left")
    unknown = joined[POSITION_COLUMN].null_count()
    if unknown:
        message = f"{unknown} cited primary rule(s) are not in the order of their ruleset"
        raise Stage1InputError(message)
    return (
        joined.filter(pl.col(RULE_COUNT_COLUMN) > 1)
        .with_columns(
            (pl.col(POSITION_COLUMN) / (pl.col(RULE_COUNT_COLUMN) - 1)).alias(NORMALIZED_COLUMN)
        )
        .with_columns(
            (pl.col(NORMALIZED_COLUMN) * POSITION_BIN_COUNT)
            .floor()
            .clip(upper_bound=POSITION_BIN_COUNT - 1)
            .cast(pl.Int64)
            .alias(BIN_COLUMN)
        )
    )


def _uniform_shares(rule_count: int) -> np.ndarray:
    positions = np.arange(rule_count) / (rule_count - 1)
    bins = np.minimum(np.floor(positions * POSITION_BIN_COUNT), POSITION_BIN_COUNT - 1)
    return np.bincount(bins.astype(int), minlength=POSITION_BIN_COUNT) / rule_count


def _histograms_by(
    cited: pl.DataFrame, column: str, expected: Mapping[str, np.ndarray]
) -> dict[str, PositionHistogram]:
    return {
        str(key): _histogram(group, expected)
        for (key,), group in cited.sort(column).group_by(column, maintain_order=True)
    }


def _histogram(cited: pl.DataFrame, expected: Mapping[str, np.ndarray]) -> PositionHistogram:
    count = cited.height
    if count == 0:
        zeros = (0.0,) * POSITION_BIN_COUNT
        return PositionHistogram(cited=0, mean=None, observed=zeros, expected=zeros)
    observed = np.bincount(cited[BIN_COLUMN].to_numpy(), minlength=POSITION_BIN_COUNT) / count
    per_ruleset = cited[RULESET_ID_COLUMN].value_counts()
    uniform = (
        np.sum(
            [expected[str(ruleset_id)] * int(size) for ruleset_id, size in per_ruleset.iter_rows()],
            axis=0,
        )
        / count
    )
    return PositionHistogram(
        cited=count,
        mean=float(cited[NORMALIZED_COLUMN].to_numpy().mean()),
        observed=tuple(float(share) for share in observed),
        expected=tuple(float(share) for share in uniform),
    )
