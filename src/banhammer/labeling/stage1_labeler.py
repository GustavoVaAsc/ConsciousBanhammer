"""Stage 1 of the judge cascade: asks the local judge for the verdict of every pair (D29, D43)."""

import polars as pl

from banhammer.labeling.constants import (
    ANSWER_SOURCE_COLUMN,
    CONFIDENCE_COLUMN,
    CONFIDENCE_SOURCE_COLUMN,
    DISCRETION_USED_COLUMN,
    HIT_P_YES_FIELD,
    HIT_RULE_ID_FIELD,
    HIT_RULES_COLUMN,
    MAX_P_YES_COLUMN,
    PAIR_ID_COLUMN,
    PARENT_TEXT_COLUMN,
    RULE_IDS_COLUMN,
    RULESET_ID_COLUMN,
    SEVERITY_COLUMN,
    SHUFFLE_SEED_COLUMN,
    TEXT_COLUMN,
    VERDICT_COLUMN,
)
from banhammer.labeling.judge_client import JudgeUsage
from banhammer.labeling.two_step_judge import PairOutcome, TwoStepJudge
from banhammer.labeling.unanswered_guard import UnansweredGuard
from banhammer.labeling.verdict_prompt import VerdictItem

HIT_RULES_DTYPE = pl.List(pl.Struct({HIT_RULE_ID_FIELD: pl.String, HIT_P_YES_FIELD: pl.Float64}))
ANSWER_COLUMNS: dict[str, pl.DataType | type[pl.DataType]] = {
    PAIR_ID_COLUMN: pl.String,
    RULE_IDS_COLUMN: pl.List(pl.String),
    VERDICT_COLUMN: pl.String,
    SEVERITY_COLUMN: pl.Int64,
    CONFIDENCE_COLUMN: pl.Float64,
    CONFIDENCE_SOURCE_COLUMN: pl.String,
    DISCRETION_USED_COLUMN: pl.Boolean,
    MAX_P_YES_COLUMN: pl.Float64,
    HIT_RULES_COLUMN: HIT_RULES_DTYPE,
    ANSWER_SOURCE_COLUMN: pl.String,
    SHUFFLE_SEED_COLUMN: pl.Int64,
}
ANSWER_SCHEMA = pl.Schema(ANSWER_COLUMNS)
UNANSWERED_REMEDY = (
    "if the judge refuses them for a known reason, such as pairs longer than its context, raise "
    "labeling.max_consecutive_invalid and labeling.max_invalid_share in params.yaml (raise both "
    "if the refusals are expected); otherwise the judge, the prompt or the schema is wrong"
)


def _row(outcome: PairOutcome) -> dict[str, object]:
    answer = outcome.answer
    return {
        PAIR_ID_COLUMN: outcome.pair_id,
        RULE_IDS_COLUMN: None if answer is None else list(answer.rule_ids),
        VERDICT_COLUMN: None if answer is None else answer.verdict.value,
        SEVERITY_COLUMN: None if answer is None else answer.severity,
        CONFIDENCE_COLUMN: outcome.confidence,
        CONFIDENCE_SOURCE_COLUMN: None
        if outcome.confidence_source is None
        else outcome.confidence_source.value,
        DISCRETION_USED_COLUMN: None if answer is None else answer.discretion_used,
        MAX_P_YES_COLUMN: outcome.max_p_yes,
        HIT_RULES_COLUMN: None
        if outcome.hits is None
        else [hit.model_dump() for hit in outcome.hits],
        ANSWER_SOURCE_COLUMN: outcome.source.value,
        SHUFFLE_SEED_COLUMN: outcome.shuffle_seed,
    }


class Stage1Labeler:
    """Asks the two-step judge about each pair, through the call cache and the budget (D24).

    The pairs are taken in order of ruleset, then pair id, so the system turn of a ruleset is
    computed once by the server (D17). A pair the judge cannot answer is kept with null fields
    and `answer_source` `rejected` (the judge refused it, e.g. it is too long) or `exhausted`
    (a call failed or gave an answer outside the schema or the rules flagged), and the run goes
    on; such a pair goes to Stage 2. A judge that is gone, a bad key or a spent budget stop the
    run, and so do the two limits of `UnansweredGuard`. The answers already stored stay in the
    call cache.

    The labeler owns the judge client behind the two-step judge; `usage` reports what it cost.
    """

    def __init__(
        self, judge: TwoStepJudge, max_consecutive_invalid: int, max_invalid_share: float
    ) -> None:
        """Take the two-step judge and the two limits on pairs left unanswered."""
        self._judge = judge
        self._max_consecutive_invalid = max_consecutive_invalid
        self._max_invalid_share = max_invalid_share

    @property
    def usage(self) -> JudgeUsage:
        """What the judge cost so far, as the client reports it."""
        return self._judge.usage

    def label(self, items: pl.DataFrame) -> pl.DataFrame:
        """One row per pair of `items`, sorted by ruleset and pair id, with the answer fields.

        `items` has the columns `pair_id`, `ruleset_id`, `parent_text` and `text`, one row per
        pair.

        Raises:
            InvalidStreakError: Too many pairs in a row were left unanswered.
            InvalidShareError: The unanswered pairs are above `max_invalid_share` of all.
            BudgetExceededError: The judge budget is spent before every pair is answered.
            JudgeError: A judge call failed; the answers received so far stay in the cache.
        """
        ordered = items.sort(RULESET_ID_COLUMN, PAIR_ID_COLUMN)
        guard = UnansweredGuard(
            ordered.height,
            self._max_consecutive_invalid,
            self._max_invalid_share,
            subject="pairs",
            remedy=UNANSWERED_REMEDY,
        )
        rows: list[dict[str, object]] = []
        for record in ordered.iter_rows(named=True):
            outcome = self._judge.judge(self._item(record))
            guard.record(unanswered=outcome.answer is None)
            rows.append(_row(outcome))
        return pl.DataFrame(rows, schema=ANSWER_SCHEMA)

    @staticmethod
    def _item(record: dict[str, object]) -> VerdictItem:
        return VerdictItem.model_validate(
            {
                "pair_id": record[PAIR_ID_COLUMN],
                "ruleset_id": record[RULESET_ID_COLUMN],
                "parent": record[PARENT_TEXT_COLUMN],
                "message": record[TEXT_COLUMN],
            }
        )
