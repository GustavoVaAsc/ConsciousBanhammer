"""The label of each pair from the answers of the two models, and the frame of all of them.

Functional module: stateless transformations of the answers of a pair into a record and of the
records into a frame.
"""

from collections.abc import Sequence

import polars as pl

from banhammer.core.constants import SEVERITY_MIN, Verdict
from banhammer.labeling.constants import (
    AGREE_COLUMN,
    HIT_RULE_IDS_COLUMN,
    LEAD_FAILURE_COLUMN,
    LEAD_MODEL_COLUMN,
    LEAD_REVISION_COLUMN,
    PAIR_ID_COLUMN,
    PROMPT_VERSION_COLUMN,
    RULE_IDS_COLUMN,
    SECOND_FAILURE_COLUMN,
    SECOND_MODEL_COLUMN,
    SECOND_REVISION_COLUMN,
    SECOND_RULE_IDS_COLUMN,
    SECOND_SEVERITY_COLUMN,
    SECOND_VERDICT_COLUMN,
    SEVERITY_COLUMN,
    VERDICT_COLUMN,
)
from banhammer.labeling.hit_detector import HitReading
from banhammer.labeling.stepb_labelling_records import PairLabel, StepBLabellingProvenance
from banhammer.labeling.stepb_panel import ModelAnswer, PanelAnswer
from banhammer.labeling.verdict_answer import VerdictAnswer

LABEL_COLUMNS: dict[str, pl.DataType | type[pl.DataType]] = {
    PAIR_ID_COLUMN: pl.String,
    HIT_RULE_IDS_COLUMN: pl.List(pl.String),
    VERDICT_COLUMN: pl.String,
    SEVERITY_COLUMN: pl.Int64,
    RULE_IDS_COLUMN: pl.List(pl.String),
    LEAD_FAILURE_COLUMN: pl.String,
    SECOND_VERDICT_COLUMN: pl.String,
    SECOND_SEVERITY_COLUMN: pl.Int64,
    SECOND_RULE_IDS_COLUMN: pl.List(pl.String),
    SECOND_FAILURE_COLUMN: pl.String,
    AGREE_COLUMN: pl.Boolean,
}
LABEL_SCHEMA = pl.Schema(LABEL_COLUMNS)


def pass_label(pair_id: str) -> PairLabel:
    """The label of a pair with no hit: V0 from both models, with no call and no failure."""
    return PairLabel(
        pair_id=pair_id,
        hit_rule_ids=(),
        verdict=Verdict.V0,
        severity=SEVERITY_MIN,
        rule_ids=(),
        lead_failure=None,
        second_verdict=Verdict.V0,
        second_severity=SEVERITY_MIN,
        second_rule_ids=(),
        second_failure=None,
        agree=True,
    )


def panel_label(pair_id: str, hits: Sequence[HitReading], answer: PanelAnswer) -> PairLabel:
    """The label of a pair with hits from the answers of the lead and the second model."""
    lead = _answer_of(answer.lead)
    second = _answer_of(answer.second)
    return PairLabel(
        pair_id=pair_id,
        hit_rule_ids=tuple(hit.rule_id for hit in hits),
        verdict=None if lead is None else lead.verdict,
        severity=None if lead is None else lead.severity,
        rule_ids=None if lead is None else lead.rule_ids,
        lead_failure=answer.lead.failure,
        second_verdict=None if second is None else second.verdict,
        second_severity=None if second is None else second.severity,
        second_rule_ids=None if second is None else second.rule_ids,
        second_failure=answer.second.failure,
        agree=None if lead is None or second is None else lead.verdict is second.verdict,
    )


def labels_frame(labels: Sequence[PairLabel], provenance: StepBLabellingProvenance) -> pl.DataFrame:
    """The labels as a frame, one row each in the given order, with the provenance columns."""
    rows = [label.model_dump(mode="json") for label in labels]
    return pl.DataFrame(rows, schema=LABEL_SCHEMA).with_columns(
        pl.lit(provenance.prompt_version).alias(PROMPT_VERSION_COLUMN),
        pl.lit(provenance.lead.model).alias(LEAD_MODEL_COLUMN),
        pl.lit(provenance.lead.revision).alias(LEAD_REVISION_COLUMN),
        pl.lit(provenance.second.model).alias(SECOND_MODEL_COLUMN),
        pl.lit(provenance.second.revision).alias(SECOND_REVISION_COLUMN),
    )


def _answer_of(answer: ModelAnswer) -> VerdictAnswer | None:
    return None if answer.result is None else answer.result.answer
