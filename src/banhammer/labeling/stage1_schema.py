"""The pandera schema of the Stage-1 labels (D28).

A frame is validated through `banhammer.messages.validate_frame`, which reports checks and
counts, never row values (H12).
"""

import pandera.polars as pa
import polars as pl

from banhammer.core.constants import SEVERITY_MAX, SEVERITY_MIN, Verdict
from banhammer.labeling.constants import (
    ANSWER_SOURCE_COLUMN,
    CONFIDENCE_COLUMN,
    CONFIDENCE_MAX,
    CONFIDENCE_MIN,
    CONFIDENCE_SOURCE_COLUMN,
    DISCRETION_USED_COLUMN,
    HIT_P_YES_FIELD,
    HIT_RULE_ID_FIELD,
    HIT_RULES_COLUMN,
    MAX_P_YES_COLUMN,
    NEEDS_STAGE2_COLUMN,
    PROMPT_HASH_LENGTH,
    RULE_IDS_COLUMN,
    SEVERITY_COLUMN,
    VERDICT_COLUMN,
    AnswerSource,
    ConfidenceSource,
)

NON_EMPTY = {"min_value": 1}
HASH_LENGTH = {"min_value": PROMPT_HASH_LENGTH, "max_value": PROMPT_HASH_LENGTH}
ANSWERED_SOURCES = [AnswerSource.CACHE.value, AnswerSource.JUDGE.value]
UNANSWERED_SOURCES = [AnswerSource.REJECTED.value, AnswerSource.EXHAUSTED.value]
ANSWER_FIELDS = (
    RULE_IDS_COLUMN,
    SEVERITY_COLUMN,
    CONFIDENCE_COLUMN,
    CONFIDENCE_SOURCE_COLUMN,
    DISCRETION_USED_COLUMN,
    MAX_P_YES_COLUMN,
    HIT_RULES_COLUMN,
)
HIT_RULE_IDS = pl.col(HIT_RULES_COLUMN).list.eval(pl.element().struct.field(HIT_RULE_ID_FIELD))
HIT_P_YES_MAX = (
    pl.col(HIT_RULES_COLUMN)
    .list.eval(pl.element().struct.field(HIT_P_YES_FIELD))
    .list.max()
    .fill_null(0.0)
)


class Stage1LabelsSchema(pa.DataFrameModel):
    """One row per pair: the Stage-1 answer, where it came from and whether Stage 2 must see it.

    A pair the judge could not answer (`answer_source` `rejected` or `exhausted`) has null
    answer fields and is flagged for Stage 2. An answered pair has every field, a (verdict,
    severity) pair on the grid of D7, no rule ids exactly when the verdict is V0, and
    `shuffle_seed` is the seed that shuffled its rule ids in the prompt.
    """

    pair_id: str = pa.Field(unique=True, str_length=NON_EMPTY)
    # D28: pandera reads the annotation as the dtype, so a parametrized dtype instance is needed
    rule_ids: pl.List(pl.String) = pa.Field(nullable=True)  # type: ignore[valid-type]
    verdict: str | None = pa.Field(nullable=True, isin=[verdict.value for verdict in Verdict])
    severity: int | None = pa.Field(nullable=True, ge=SEVERITY_MIN, le=SEVERITY_MAX)
    confidence: float | None = pa.Field(nullable=True, ge=CONFIDENCE_MIN, le=CONFIDENCE_MAX)
    confidence_source: str | None = pa.Field(
        nullable=True, isin=[source.value for source in ConfidenceSource]
    )
    discretion_used: bool | None = pa.Field(nullable=True)
    max_p_yes: float | None = pa.Field(nullable=True, ge=CONFIDENCE_MIN, le=CONFIDENCE_MAX)
    # D28: pandera reads the annotation as the dtype, so a parametrized dtype instance is needed
    hit_rules: pl.List(  # type: ignore[valid-type]
        pl.Struct({HIT_RULE_ID_FIELD: pl.String, HIT_P_YES_FIELD: pl.Float64})
    ) = pa.Field(nullable=True)
    answer_source: str = pa.Field(isin=ANSWERED_SOURCES + UNANSWERED_SOURCES)
    prompt_version: str = pa.Field(str_length=NON_EMPTY)
    prompt_hash: str = pa.Field(str_length=HASH_LENGTH)
    model: str = pa.Field(str_length=NON_EMPTY)
    revision: str = pa.Field(str_length=NON_EMPTY)
    shuffle_seed: int = pa.Field(ge=0)
    needs_stage2: bool

    class Config:
        """Strict columns in a fixed order, no coercion."""

        strict = True
        ordered = True

    @pa.dataframe_check
    @classmethod
    def verdict_and_severity_are_on_the_grid(cls, data: pa.PolarsData) -> pl.LazyFrame:
        """A verdict is paired only with a severity it admits (D7)."""
        on_grid = [
            (pl.col(VERDICT_COLUMN) == verdict.value)
            & pl.col(SEVERITY_COLUMN).is_in(sorted(verdict.valid_severities))
            for verdict in Verdict
        ]
        return data.lazyframe.select(pl.col(VERDICT_COLUMN).is_null() | pl.any_horizontal(*on_grid))

    @pa.dataframe_check
    @classmethod
    def an_answer_is_whole_and_comes_from_a_call(cls, data: pa.PolarsData) -> pl.LazyFrame:
        """Every answer field is set exactly when the pair was answered by the judge or cache."""
        answered = pl.col(VERDICT_COLUMN).is_not_null()
        from_a_call = pl.col(ANSWER_SOURCE_COLUMN).is_in(ANSWERED_SOURCES)
        whole = pl.all_horizontal(
            *(pl.col(name).is_not_null() == answered for name in ANSWER_FIELDS)
        )
        return data.lazyframe.select(whole & (answered == from_a_call))

    @pa.dataframe_check
    @classmethod
    def a_pass_cites_no_rule_and_any_other_verdict_cites_one(
        cls, data: pa.PolarsData
    ) -> pl.LazyFrame:
        """V0 has no rule ids and every other verdict has at least one."""
        passed = pl.col(VERDICT_COLUMN) == Verdict.V0.value
        cites_none = pl.col(RULE_IDS_COLUMN).list.len() == 0
        return data.lazyframe.select(pl.col(VERDICT_COLUMN).is_null() | (passed == cites_none))

    @pa.dataframe_check
    @classmethod
    def an_unanswered_pair_goes_to_stage_two(cls, data: pa.PolarsData) -> pl.LazyFrame:
        """A pair without an answer has no Stage-1 verdict to accept."""
        return data.lazyframe.select(
            pl.col(VERDICT_COLUMN).is_not_null() | pl.col(NEEDS_STAGE2_COLUMN)
        )

    @pa.dataframe_check
    @classmethod
    def a_pair_without_a_hit_is_a_pass_and_a_cited_rule_is_a_hit(
        cls, data: pa.PolarsData
    ) -> pl.LazyFrame:
        """A pair with no hit is V0, a cited rule was flagged, and no hit is above `max_p_yes`."""
        no_hit_is_a_pass = (pl.col(HIT_RULES_COLUMN).list.len() > 0) | (
            pl.col(VERDICT_COLUMN) == Verdict.V0.value
        )
        cited_are_hits = pl.col(RULE_IDS_COLUMN).list.set_difference(HIT_RULE_IDS).list.len() == 0
        hits_within_max = pl.col(MAX_P_YES_COLUMN) >= HIT_P_YES_MAX
        return data.lazyframe.select(
            pl.col(VERDICT_COLUMN).is_null() | (no_hit_is_a_pass & cited_are_hits & hits_within_max)
        )

    @pa.dataframe_check
    @classmethod
    def the_confidence_source_says_whether_a_hit_was_found(
        cls, data: pa.PolarsData
    ) -> pl.LazyFrame:
        """A pair with no hit has the confidence source `no_hit`, and any other has `verdict`."""
        no_hit = pl.col(HIT_RULES_COLUMN).list.len() == 0
        says_no_hit = pl.col(CONFIDENCE_SOURCE_COLUMN) == ConfidenceSource.NO_HIT.value
        return data.lazyframe.select(pl.col(VERDICT_COLUMN).is_null() | (no_hit == says_no_hit))
