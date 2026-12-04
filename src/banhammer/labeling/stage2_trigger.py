"""The Stage-2 trigger of the judge cascade (proposal 6.1, D29).

Functional module: a pure function from Stage-1 labels to the pairs that need Stage 2.
"""

from collections.abc import Collection

import polars as pl

from banhammer.core.constants import Verdict
from banhammer.labeling.constants import (
    CONFIDENCE_COLUMN,
    NEEDS_STAGE2_COLUMN,
    RULE_IDS_COLUMN,
    VERDICT_COLUMN,
)

SEVERE_VERDICTS = [Verdict.V2.value, Verdict.V3.value]


def stage2_trigger(
    labels: pl.DataFrame, discretion_rule_ids: Collection[str], threshold: float
) -> pl.Series:
    """Whether each pair needs Stage 2, as a boolean series named `needs_stage2`.

    A pair does when any of these holds: the Stage-1 confidence is below `threshold`; the verdict
    is V2 or V3; the primary rule, the first of `rule_ids`, is one of `discretion_rule_ids`, the
    rules flagged as needing discretion. A pair with no usable Stage-1 answer (null verdict) has
    no Stage-1 verdict to accept, so it goes to Stage 2 too.

    `labels` has the columns `rule_ids`, `verdict` and `confidence`.
    """
    primary = pl.col(RULE_IDS_COLUMN).list.first()
    reasons = (
        pl.col(VERDICT_COLUMN).is_null(),
        pl.col(CONFIDENCE_COLUMN) < threshold,
        pl.col(VERDICT_COLUMN).is_in(SEVERE_VERDICTS),
        primary.is_in(list(discretion_rule_ids)),
    )
    return labels.select(
        pl.any_horizontal(*(reason.fill_null(value=False) for reason in reasons)).alias(
            NEEDS_STAGE2_COLUMN
        )
    ).to_series()
