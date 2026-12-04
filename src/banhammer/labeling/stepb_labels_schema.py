"""The pandera schema of the hosted Step-B labels (D28).

A frame is validated through `banhammer.messages.validate_frame`, which reports checks and
counts, never row values (H12).
"""

import pandera.polars as pa
import polars as pl

from banhammer.core.constants import SEVERITY_MAX, SEVERITY_MIN, Verdict
from banhammer.labeling.constants import (
    AGREE_COLUMN,
    HIT_RULE_IDS_COLUMN,
    LEAD_FAILURE_COLUMN,
    RULE_IDS_COLUMN,
    SECOND_FAILURE_COLUMN,
    SECOND_RULE_IDS_COLUMN,
    SECOND_SEVERITY_COLUMN,
    SECOND_VERDICT_COLUMN,
    SEVERITY_COLUMN,
    VERDICT_COLUMN,
)
from banhammer.labeling.stepb_records import StepBFailure

NON_EMPTY = {"min_value": 1}
FAILURES = [failure.value for failure in StepBFailure]
LEAD_COLUMNS = (VERDICT_COLUMN, SEVERITY_COLUMN, RULE_IDS_COLUMN, LEAD_FAILURE_COLUMN)
SECOND_COLUMNS = (
    SECOND_VERDICT_COLUMN,
    SECOND_SEVERITY_COLUMN,
    SECOND_RULE_IDS_COLUMN,
    SECOND_FAILURE_COLUMN,
)
BOTH_MODELS = (LEAD_COLUMNS, SECOND_COLUMNS)


def _on_the_grid(verdict: str, severity: str) -> pl.Expr:
    on_grid = [
        (pl.col(verdict) == member.value) & pl.col(severity).is_in(sorted(member.valid_severities))
        for member in Verdict
    ]
    return pl.col(verdict).is_null() | pl.any_horizontal(*on_grid)


def _is_whole_exactly_when_answered(columns: tuple[str, str, str, str]) -> pl.Expr:
    verdict, severity, rule_ids, failure = columns
    answered = pl.col(verdict).is_not_null()
    return pl.all_horizontal(
        pl.col(severity).is_not_null() == answered,
        pl.col(rule_ids).is_not_null() == answered,
        pl.col(failure).is_null() == answered,
    )


def _cites_a_rule_exactly_when_it_is_a_violation(columns: tuple[str, str, str, str]) -> pl.Expr:
    verdict, _, rule_ids, _ = columns
    return pl.col(verdict).is_null() | (
        (pl.col(verdict) == Verdict.V0.value) == (pl.col(rule_ids).list.len() == 0)
    )


def _cites_only_hit_rules(columns: tuple[str, str, str, str]) -> pl.Expr:
    _, _, rule_ids, _ = columns
    return pl.col(rule_ids).is_null() | (
        pl.col(rule_ids).list.set_difference(pl.col(HIT_RULE_IDS_COLUMN)).list.len() == 0
    )


class StepBLabelsSchema(pa.DataFrameModel):
    """One row per pair: the lead model's label, the second opinion, and whether they agree.

    `verdict`, `severity` and `rule_ids` are the final label and the lead model's; `second_*` are
    the second model's. Each model's answer is whole (verdict, severity and rule ids, on the grid
    of D7, V0 citing no rule and any other verdict at least one, all of them hit rules) exactly
    when its failure is null, so a pair a model refused or failed is marked and never a pass.
    A pair with no hit rule is V0 from both with no failure. `agree` is null unless both
    models answered, and then says whether their verdicts are the same.
    """

    pair_id: str = pa.Field(unique=True, str_length=NON_EMPTY)
    # D28: pandera reads the annotation as the dtype, so a parametrized dtype instance is needed
    hit_rule_ids: pl.List(pl.String)  # type: ignore[valid-type]
    verdict: str | None = pa.Field(nullable=True, isin=[member.value for member in Verdict])
    severity: int | None = pa.Field(nullable=True, ge=SEVERITY_MIN, le=SEVERITY_MAX)
    # D28: pandera reads the annotation as the dtype, so a parametrized dtype instance is needed
    rule_ids: pl.List(pl.String) = pa.Field(nullable=True)  # type: ignore[valid-type]
    lead_failure: str | None = pa.Field(nullable=True, isin=FAILURES)
    second_verdict: str | None = pa.Field(nullable=True, isin=[member.value for member in Verdict])
    second_severity: int | None = pa.Field(nullable=True, ge=SEVERITY_MIN, le=SEVERITY_MAX)
    # D28: pandera reads the annotation as the dtype, so a parametrized dtype instance is needed
    second_rule_ids: pl.List(pl.String) = pa.Field(nullable=True)  # type: ignore[valid-type]
    second_failure: str | None = pa.Field(nullable=True, isin=FAILURES)
    agree: bool | None = pa.Field(nullable=True)
    prompt_version: str = pa.Field(str_length=NON_EMPTY)
    lead_model: str = pa.Field(str_length=NON_EMPTY)
    lead_revision: str = pa.Field(str_length=NON_EMPTY)
    second_model: str = pa.Field(str_length=NON_EMPTY)
    second_revision: str = pa.Field(str_length=NON_EMPTY)

    class Config:
        """Strict columns in a fixed order, no coercion."""

        strict = True
        ordered = True

    @pa.dataframe_check
    @classmethod
    def a_verdict_is_paired_only_with_a_severity_it_admits(
        cls, data: pa.PolarsData
    ) -> pl.LazyFrame:
        """Both models' verdicts are on the valid grid (D7)."""
        return data.lazyframe.select(
            _on_the_grid(VERDICT_COLUMN, SEVERITY_COLUMN)
            & _on_the_grid(SECOND_VERDICT_COLUMN, SECOND_SEVERITY_COLUMN)
        )

    @pa.dataframe_check
    @classmethod
    def an_answer_is_whole_exactly_when_the_model_did_not_fail(
        cls, data: pa.PolarsData
    ) -> pl.LazyFrame:
        """A model's verdict, severity and rule ids are set together, and its failure is not."""
        return data.lazyframe.select(
            pl.all_horizontal(
                *(_is_whole_exactly_when_answered(columns) for columns in BOTH_MODELS)
            )
        )

    @pa.dataframe_check
    @classmethod
    def a_pass_cites_no_rule_and_any_other_verdict_cites_one(
        cls, data: pa.PolarsData
    ) -> pl.LazyFrame:
        """V0 has no rule ids and every other verdict has at least one, for both models."""
        return data.lazyframe.select(
            pl.all_horizontal(
                *(_cites_a_rule_exactly_when_it_is_a_violation(columns) for columns in BOTH_MODELS)
            )
        )

    @pa.dataframe_check
    @classmethod
    def a_cited_rule_is_a_hit_rule(cls, data: pa.PolarsData) -> pl.LazyFrame:
        """Both models cite only the rules Step A flagged for the pair."""
        return data.lazyframe.select(
            pl.all_horizontal(*(_cites_only_hit_rules(columns) for columns in BOTH_MODELS))
        )

    @pa.dataframe_check
    @classmethod
    def a_pair_with_no_hit_is_a_pass_for_both_models(cls, data: pa.PolarsData) -> pl.LazyFrame:
        """A pair with no hit rule is V0 from both models, with no failure."""
        no_hit = pl.col(HIT_RULE_IDS_COLUMN).list.len() == 0
        passed = (
            (pl.col(VERDICT_COLUMN) == Verdict.V0.value)
            & (pl.col(SECOND_VERDICT_COLUMN) == Verdict.V0.value)
        ).fill_null(value=False)
        return data.lazyframe.select(~no_hit | passed)

    @pa.dataframe_check
    @classmethod
    def the_agreement_says_whether_the_two_verdicts_are_the_same(
        cls, data: pa.PolarsData
    ) -> pl.LazyFrame:
        """`agree` is null unless both answered, and then it is whether the verdicts are equal."""
        both = pl.col(VERDICT_COLUMN).is_not_null() & pl.col(SECOND_VERDICT_COLUMN).is_not_null()
        same = pl.col(VERDICT_COLUMN) == pl.col(SECOND_VERDICT_COLUMN)
        return data.lazyframe.select(
            (pl.col(AGREE_COLUMN).is_not_null() == both) & (~both | (pl.col(AGREE_COLUMN) == same))
        )
